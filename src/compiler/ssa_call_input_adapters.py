"""Adapt logical values to already compiled physical buffer contracts."""
from __future__ import annotations

import contextlib
from itertools import chain
from math import prod
import time

from .identity_concordance import current_identity_book, Derived, Mode
from .concordance_declarations import (
    CONTROL_CAST, PHYSICAL_CALL_INPUT_ADAPTATION, CALL_INPUT_CONVERSION,
    CALL_INPUT_STORAGE,
    KERNEL_INPUT_CONVERSION,
)
from .ssa_record_return_state import (
    mint_ssa_value, ssa_value_identity_cell, identity_cells,
    posted_ssa_value_fact, revise_ssa_value,
)
from .frame_identity_book import _frame_owner_book, _frame_cite, _frame_value_cell
from ..transmogrifier.ssa import Instr, SSAValue
from ..transmogrifier.dtype_layout import resolve as resolve_dtype_layout


_NUMERIC_DTYPES = {'bool', 'int32', 'int64', 'float32', 'float64'}


def _numeric_physical_name(dtype):
    """Return the declared storage name for a supported numeric spelling."""
    layout = resolve_dtype_layout(dtype)
    return layout.name if layout is not None and layout.name in _NUMERIC_DTYPES else None


def _publish_converted_frame_binding(call_records, caller, callee, instruction,
                                     formal, actual, converted, conversion_cell):
    """The native frame is a converted view of the source argument edge."""
    if not instruction.attributes.get('source_linked') or instruction.attributes.get('plan_callsite_id') is None:
        return
    from dataclasses import replace
    from .identity_concordance import ConcordanceRefusal
    book = current_identity_book()
    if call_records is None or call_records.book is not book:
        raise ConcordanceRefusal('source call conversion lacks its authoritative call table')
    records = tuple(call_records.get(str(caller.name), ()))
    matches = tuple((index, record) for index, record in enumerate(records)
                    if record.callsite_id == instruction.attributes['plan_callsite_id']
                    and str(record.callee_symbol) == str(callee.name)
                    and record.resolution == 'native_call')
    if len(matches) != 1:
        raise ConcordanceRefusal('source call conversion lacks one exact native activation')
    index, record = matches[0]
    old = tuple((kind, source) for value_id, kind, source in record.frame_bindings
                if int(value_id) == int(formal.id))
    if (len(old) != 1 or old[0][0] not in {'caller_value', 'caller_storage', 'caller_alias'}
            or int(old[0][1]) != int(actual.id)):
        raise ConcordanceRefusal('source call conversion disagrees with its current physical frame')
    bindings = tuple((value_id, 'caller_value', int(converted.id))
                     if int(value_id) == int(formal.id) else (value_id, kind, source)
                     for value_id, kind, source in record.frame_bindings)
    revised = list(records)
    revised[index] = replace(record, frame_bindings=bindings)
    # The semantic PlanCall argument stays original. The existing Cast and
    # conversion receipt own this exact activation's physical argument, so
    # later frame projection cannot restore the old bool over its int64 view.
    call_records.assign(str(caller.name), tuple(revised),
                        sources=(record.cell, conversion_cell,
                                 ssa_value_identity_cell(caller, converted.id)),
                        stage=PHYSICAL_CALL_INPUT_ADAPTATION)


def call_input_rank_updates(callee, actual, formal, *, by_value_kernel_formal=False):
    """Rank updates for one already-bound call edge; the caller posts changes."""
    # N4 advance_pieces region111 converts scalar int64 zero to double for
    # index_assign_double's %values pointer. A shared repository kernel's
    # buffer formal may also receive spans from other calls; its shape is
    # not a shape equality with this caller's scalar. Copying rank1 onto
    # that Cast invented a span with no extent origin. The declared kernel
    # ABI owns pointer/value transport, while each actual owns its axes.
    if (callee.metadata or {}).get('llvm_argument_names'):
        return ()
    def rank(value):
        return max(
            len(tuple(value.shape or ())),
            int((value.accounting or {}).get('program_abi_rank', 0) or 0),
            int((value.accounting or {}).get('ssa_call_rank', 0) or 0),
        )
    actual_rank, formal_rank = rank(actual), rank(formal)
    call_rank = 0 if by_value_kernel_formal else max(actual_rank, formal_rank)
    return tuple((value, call_rank) for value, own_rank in (
        (actual, actual_rank), (formal, formal_rank),
    ) if own_rank != call_rank and call_rank != 0)


def _concord_exact_region_feed_dtypes(
    functions, changes=None, *, defer_unsettled_region_call_results=False,
) -> int:
    """Restore exact region-feed views after result projection rewiring.

    A planned-region call records the dtype of every feed at the moment the
    region is cut. Product wiring can later replace that occurrence with a
    projection carrying the producer's *logical* result dtype. Those facts
    may differ when the producer uses a wider physical buffer, but the call
    view and its callee formal must retain the exact feed contract.

    This is a view correction, not a value conversion: the SSA id and buffer
    identity stay unchanged. A real physical mismatch is left for the
    adapter below, which inserts a Cast. Both sides consume one concordance
    page so another call cannot silently reinterpret the identity.
    """
    from .concordance_declarations import (
        EXACT_REGION_FEED_DTYPE, PHYSICAL_CALL_INPUT_ADAPTATION, CALL_EDGE,
    )
    from .identity_concordance import ConcordanceRefusal, Derived, Mode
    from .ssa_record_return_state import ssa_value_identity_cell
    from .ssa_record_return_state import function_scope_of
    from .structural_concordance import function_value_structure, boundary_transport

    book = current_identity_book()
    page = book.page('exact_region_feed_dtype')
    changed = 0
    from .ssa_record_return_state import accepted_ssa_component

    def revise_value_row(owner, value_id, dtype, shape, *causes, physical=None):
        """The exact feed dtype installed on ``value_id`` of ``owner`` is a
        REVISE of its ``ssa_value`` row, DERIVED from the row's previous
        cell and ``causes`` (the feed concordance cell, the other side's
        value cell)."""
        from .ssa_record_return_state import revise_ssa_value

        return revise_ssa_value(
            owner, int(value_id), dtype=dtype, shape=shape,
            stage=PHYSICAL_CALL_INPUT_ADAPTATION, sources=causes, book=book,
            **({} if physical is None else {'physical': physical}),
        )

    for caller in functions.values():
        if accepted_ssa_component(caller):
            continue
        # A call occurrence is not the storage authority. In the compiler's
        # Kahn-frontier micro-test, a loop-result Phi produced int64, while
        # the earlier region cut expected float64. Retyping the same-ID call
        # occurrence made the native store read integer bytes as a double.
        # Resolve the exact producer/formal before creating any typed view;
        # a representation mismatch must reach the existing Cast adapter.
        residents = {int(value.id): value for value in caller.args}
        residents.update(
            (int(item.res.id), item.res)
            for owner_block in caller.blocks.values()
            for item in owner_block.instrs if item.res is not None
        )
        for block in caller.blocks.values():
            for instruction in block.instrs:
                if instruction.op not in {'Call', 'call'}:
                    continue
                feed_dtypes = tuple(
                    str(dtype or '')
                    for dtype in instruction.attributes.get('feed_dtypes', ())
                )
                feed_ids = tuple(map(
                    int, instruction.attributes.get('feed_ids', ())
                ))
                callee = functions.get(str(
                    instruction.attributes.get('callee', '')
                ))
                if (
                    callee is None
                    or not callee.metadata.get('source_region_integral')
                    or len(feed_dtypes) != len(instruction.args)
                    or len(feed_ids) != len(instruction.args)
                    or len(instruction.args) != len(callee.args)
                ):
                    continue
                # The region was cut before source-linked call results were
                # settled.  Once result settlement has attached the exact
                # callee-output edge to the owner resident, that edge revises
                # the provisional cut-time feed dtype.  This is the recorded
                # capture identity itself (feed id == owner value id), not a
                # reconstruction from a consumer or from the Phi downstream.
                revised_feed_dtypes = list(feed_dtypes)
                authoritative_residents = []
                settled_physical_results = []
                for position, (actual, feed_id) in enumerate(zip(
                    instruction.args, feed_ids,
                )):
                    feed_resident = residents.get(int(feed_id))
                    actual_resident = residents.get(int(actual.id))
                    # A numeric conversion retains its exact source producer.
                    # feed_ids may still name a preheader seed while this
                    # occurrence consumes the loop update. Follow only the
                    # posted conversion edge, never a guessed capture alias.
                    conversion_row = (actual.accounting or {}).get('call_input_conversion')
                    if (isinstance(conversion_row, tuple) and len(conversion_row) == 4
                            and conversion_row[0] == str(caller.name)
                            and conversion_row[2] == str(callee.name)
                            and int(conversion_row[3]) == int(callee.args[position].id)):
                        conversion_fact = book.page('call_input_conversion').latest(conversion_row)
                        if (conversion_fact is not None
                                and int(conversion_fact[0]) == int(actual.id)):
                            actual_resident = residents.get(int(conversion_row[1]), actual_resident)
                    # A returned aggregate member can replace the provisional
                    # value captured when the region was cut while retaining
                    # that cut-time value in ``feed_ids``.  The actual
                    # occurrence's ``ssa_call_result_from`` edge is the exact
                    # producer publication; consulting the stale feed-id row
                    # first discarded that publication (Metrics.hard_failure
                    # remained float64 although coerce_metrics returned bool).
                    # Prefer the producer-backed actual, then the authored
                    # capture.  This is the same structural rule used below
                    # for declared reference residents: consumers read the
                    # published producer view before a provisional cut view.
                    from .identity_concordance import loop_scope_declarations
                    carried_resident = actual_resident is not None and any(
                        int(rebind['outer']) == int(feed_id)
                        and int(rebind['carried']) == int(actual_resident.id)
                        for scope in loop_scope_declarations(book, caller.name)
                        for rebind in scope['rebinds']
                    )
                    resident = (
                        actual_resident
                        if actual_resident is not None and (
                            (actual_resident.accounting or {}).get('ssa_call_result_from')
                            or carried_resident
                        )
                        else feed_resident
                    )
                    if resident is None:
                        resident = actual_resident
                    authoritative_residents.append(resident)
                    resident_accounting = {} if resident is None else (resident.accounting or {})
                    formal_accounting = callee.args[position].accounting or {}
                    result_origin = resident_accounting.get('ssa_call_result_from')
                    settled_physical_result = bool(
                        resident is not None
                        and isinstance(result_origin, tuple) and len(result_origin) == 2
                        and result_origin == formal_accounting.get('ssa_call_result_from')
                        and resident_accounting.get('physical_dtype') == str(resident.dtype)
                        and formal_accounting.get('physical_dtype') == str(resident.dtype)
                        and str(resident.dtype) in _NUMERIC_DTYPES
                    )
                    settled_physical_results.append(settled_physical_result)
                    # Program: the list probe's ``total + len(xs)`` region,
                    # cut while ``total`` (the if-merge Phi, 21) was still the
                    # planner's provisional float64; scalar settlement later
                    # revised the shared row to int64.  Wrong record: the
                    # instruction's cut-time ``feed_dtypes`` copy was kept as
                    # the exact feed, so the int64 actual was cast to float64
                    # and the formal row revised back to float64.  Rule: once
                    # result settlement has run (the non-deferred pass), a
                    # SCALAR resident's posted row is the feed's type, not
                    # only a producer-backed result's.  A span's feed is its
                    # buffer's physical type, which the cut recorded (a bool
                    # mask stored as float64 is fed as float64).
                    producer_backed = bool(
                        resident is not None
                        and (resident.accounting or {}).get(
                            'ssa_call_result_from'
                        )
                    )
                    if (
                        (not defer_unsettled_region_call_results or settled_physical_result)
                        and
                        resident is not None
                        and (
                            (resident.accounting or {}).get(
                                'ssa_call_result_from'
                            )
                            or not defer_unsettled_region_call_results
                        )
                        and str(resident.dtype or '') in _NUMERIC_DTYPES
                    ):
                        structure, _cell = function_value_structure(
                            caller, int(resident.id), book=book,
                        )
                        payload = dict(structure.children).get("payload", structure)
                        if payload.dtype is None:
                            raise ConcordanceRefusal("returned region feed has no physical type")
                        if producer_backed or structure.kind == "scalar":
                            # This is the physical call boundary. A logical
                            # dtype retained from region cutting must not
                            # overwrite the settled producer's physical width.
                            revised_feed_dtypes[position] = str(
                                payload.physical_dtype or payload.dtype
                            )
                    elif (
                        resident is not None
                        and (resident.accounting or {}).get(
                            'program_abi_storage'
                        ) == 'reference'
                        and str(resident.dtype or '') == 'opaque_ref'
                    ):
                        # Region cutting precedes constructor-field ABI
                        # settlement.  A declared reference capture can thus
                        # retain the numerical planner's provisional dtype in
                        # ``feed_dtypes`` even after the owner occurrence has
                        # been correlated with its ProgramABI handle.  The
                        # declared owner is the storage authority; carry that
                        # exact handle contract into the region formal.
                        revised_feed_dtypes[position] = 'opaque_ref'
                feed_dtypes = tuple(revised_feed_dtypes)
                instruction.attributes['feed_dtypes'] = feed_dtypes
                for position, (actual, formal, feed_id, exact_dtype, resident) in enumerate(zip(
                    instruction.args, callee.args, feed_ids, feed_dtypes,
                    authoritative_residents,
                )):
                    declared_reference = bool(
                        exact_dtype == 'opaque_ref'
                        and resident is not None
                        and (resident.accounting or {}).get(
                            'program_abi_storage'
                        ) == 'reference'
                        and str(resident.dtype or '') == 'opaque_ref'
                    )
                    if (
                        defer_unsettled_region_call_results
                        and not declared_reference
                        and not settled_physical_results[position]
                    ):
                        # The early frame pass has not settled numerical
                        # result storage yet.  It must neither revise nor
                        # publish those provisional cut-time views.  Declared
                        # references and producer-backed results whose physical
                        # storage both endpoints already declare are settled.
                        continue
                    if exact_dtype not in _NUMERIC_DTYPES and not declared_reference:
                        continue
                    # Page ``exact_region_feed_dtype`` row ``(function, value
                    # id)``: the exact dtype the value is fed (or received) as.
                    # DERIVED from the value's ``ssa_value`` cell in its own
                    # function -- the caller's feed value, the callee's formal.
                    facts = (
                        (
                            (str(caller.name), int(feed_id)),
                            (exact_dtype,), caller, int(
                                resident.id if resident is not None else actual.id
                            ),
                        ),
                        (
                            (str(callee.name), int(formal.id)),
                            (exact_dtype,), callee, int(formal.id),
                        ),
                    )
                    for row, proposed, owner, owner_value_id in facts:
                        incumbent = page.latest(row)
                        if incumbent is not None and tuple(incumbent) != proposed:
                            raise ValueError(
                                'exact region feed dtype concordance '
                                f'disagreement for {row!r}: '
                                f'recorded={incumbent!r}, proposed={proposed!r}'
                            )
                        if incumbent is None:
                            value_cell = ssa_value_identity_cell(
                                owner, owner_value_id, book=book,
                            )
                            if value_cell is None:
                                raise ConcordanceRefusal(
                                    f"exact region feed {row!r} has no published SSA identity"
                                )
                            else:
                                book.post(
                                    EXACT_REGION_FEED_DTYPE, row, proposed,
                                    stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                                    provenance=Derived(tuple(dict.fromkeys(cell for cell in (
                                        value_cell,
                                        ssa_value_identity_cell(
                                            caller,
                                            int(
                                                resident.id
                                                if resident is not None
                                                else actual.id
                                            ),
                                            book=book,
                                        ),
                                        ssa_value_identity_cell(caller, instruction.res.id, book=book)
                                        if instruction.res is not None else None,
                                    ) if cell is not None))),
                                    mode=Mode.CONCORD,
                                )

                    actual_accounting = dict(actual.accounting or {})
                    formal_accounting = dict(formal.accounting or {})
                    actual_physical = actual_accounting.get('physical_dtype')
                    if resident is not None:
                        resident_type = (resident.accounting or {}).get('physical_dtype') or resident.dtype
                        # Unit 065 ``SSASequenceDescriptor.to_mapping``: feed
                        # id 0 (int64 resident) enters
                        # ``to_mapping__planned_region_2`` formal 0 (float64).
                        # The operand is the Cast minted for that edge; it is
                        # a recorded converted view of the resident, owned by
                        # the CALL_INPUT_CONVERSION row (caller, resident id,
                        # callee, formal id) and by its own
                        # ``call_input_conversion`` accounting.  Restoring the
                        # int64 resident over it, uncounted, made the
                        # conversion mint (counted) re-run every round, so
                        # round 1 returned to round 0 with changes > 0.
                        # Rule: a conversion view owned by that record that
                        # already carries the exact dtype is kept; a stale one
                        # (dtype != exact_dtype) is still restored so the
                        # adapter mints the correct Cast.
                        owned_conversion = False
                        if actual is not resident:
                            conversion_row = (
                                str(caller.name), int(resident.id),
                                str(callee.name), int(formal.id),
                            )
                            recorded = book.page('call_input_conversion').latest(
                                conversion_row)
                            owned_conversion = (
                                recorded is not None
                                and int(recorded[0]) == int(actual.id)
                                and (actual.accounting or {}).get(
                                    'call_input_conversion'
                                ) == conversion_row
                                and str(actual.dtype) == exact_dtype
                            )
                        if resident_type in _NUMERIC_DTYPES:
                            actual_physical = resident_type
                            if owned_conversion:
                                actual_physical = (
                                    actual_accounting.get('physical_dtype')
                                    or actual.dtype
                                )
                            elif resident_type != exact_dtype:
                                instruction.args[position] = resident
                                actual = resident
                                actual_accounting = dict(resident.accounting or {})
                    formal_physical = formal_accounting.get('physical_dtype')

                    # A different explicit representation needs an
                    # elementwise adapter. Keep the source intact and only
                    # install the exact target contract on the formal.
                    if actual_physical in _NUMERIC_DTYPES and actual_physical != exact_dtype:
                        pass
                    elif actual.dtype != exact_dtype:
                        if changes is not None:
                            changes.append((
                                'actual', str(caller.name), str(callee.name),
                                int(feed_id), int(actual.id), str(actual.dtype),
                                exact_dtype, actual_physical,
                            ))
                        instruction.args[position] = SSAValue(
                            int(actual.id),
                            dtype=exact_dtype,
                            shape=tuple(actual.shape or ()),
                            device=actual.device,
                            accounting={
                                **actual_accounting,
                                'exact_region_feed_dtype': exact_dtype,
                                'exact_region_feed_source': (
                                    str(caller.name), str(callee.name),
                                    int(feed_id), int(position),
                                ),
                            },
                        )
                        actual = instruction.args[position]
                        changed += 1
                        revise_value_row(
                            caller, int(actual.id), exact_dtype, actual.shape,
                            book.latest_ref(
                                EXACT_REGION_FEED_DTYPE,
                                (str(caller.name), int(actual.id)),
                            ),
                            ssa_value_identity_cell(
                                callee, int(formal.id), book=book,
                            ),
                        )

                    if formal_physical in _NUMERIC_DTYPES and formal_physical != exact_dtype:
                        continue
                    if (
                        formal.dtype != exact_dtype
                        or formal_accounting.get('exact_region_feed_dtype')
                        != exact_dtype
                    ):
                        if changes is not None:
                            changes.append((
                                'formal', str(caller.name), str(callee.name),
                                int(feed_id), int(formal.id), str(formal.dtype),
                                exact_dtype, formal_physical,
                            ))
                        formal.dtype = exact_dtype
                        formal.accounting = {
                            **formal_accounting,
                            'ssa_call_dtype': exact_dtype,
                            'exact_region_feed_dtype': exact_dtype,
                            'exact_region_feed_source': (
                                str(caller.name), int(actual.id), int(position),
                            ),
                        }
                        revise_value_row(
                            callee, int(formal.id), exact_dtype, formal.shape,
                            book.latest_ref(
                                EXACT_REGION_FEED_DTYPE,
                                (str(callee.name), int(formal.id)),
                            ),
                            ssa_value_identity_cell(
                                caller, int(actual.id), book=book,
                            ),
                        )
                        changed += 1
                    if (str(actual.dtype) == str(formal.dtype)
                            and tuple(actual.shape or ()) == tuple(formal.shape or ())):
                        # Program: a loop body feeds planned region 3's
                        # formal (shape and dtype already equal) with a
                        # minted value whose ``ssa_value`` row posts
                        # ``physical_dtype``; the formal's row never did, so
                        # the same-representation transport below refused
                        # (producer float64, consumer None).  Wrong record:
                        # a formal left unposted where its feeding actual is
                        # posted.  Rule: the formal's unposted physical
                        # fields are DERIVED from the actual's row at the
                        # binding, through the same revise writer the
                        # dtype/shape adapter uses; a posted formal field
                        # is never overwritten.
                        source_structure, source_cell = function_value_structure(
                            caller,
                            int(actual.id),
                            book=book,
                        )

                        target_structure, target_cell = function_value_structure(
                            callee,
                            int(formal.id),
                            book=book,
                        )

                        if (
                            source_structure.kind == 'scalar'
                            and target_structure.kind == 'scalar'
                        ):
                            _inherit = {}

                            if (
                                source_structure.physical_dtype is not None
                                and target_structure.physical_dtype is None
                            ):
                                _inherit['physical_dtype'] = (
                                    source_structure.physical_dtype
                                )

                            if (
                                source_structure.declared_storage is not None
                                and target_structure.declared_storage is None
                            ):
                                _inherit['storage'] = (
                                    source_structure.declared_storage
                                )

                            if (
                                source_structure.rank is not None
                                and target_structure.rank is None
                            ):
                                _inherit['rank'] = source_structure.rank

                            if source_structure.arena and not target_structure.arena:
                                _inherit['arena'] = True

                            if _inherit:
                                revise_value_row(
                                    callee,
                                    int(formal.id),
                                    formal.dtype,
                                    formal.shape,
                                    source_structure.source,
                                    target_structure.source,
                                    physical=_inherit,
                                )

                            # Program: ``while (lim - total).item() > 0.5:
                            # total = total + 1.0`` (the region formal is
                            # the loop variable's logical graph id, whose
                            # row a scalar constant seed also posts).  Wrong
                            # record: the formal's row posted
                            # scalar/rank-0/``physical_dtype`` while the
                            # feeding actual -- a loop Phi or an arithmetic
                            # result of a region, whose operands carry no
                            # contract row -- posted none of them, so the
                            # transport refused (producer None, consumer
                            # float64).  Rule: the same carried variable at
                            # the same dtype and shape is one scalar
                            # representation; the actual's UNPOSTED physical
                            # fields are DERIVED from the formal's posted
                            # row at this binding, through the same revise
                            # writer, and a posted actual field is never
                            # overwritten.
                            _actual_inherit = {}

                            if (
                                target_structure.physical_dtype is not None
                                and source_structure.physical_dtype is None
                            ):
                                _actual_inherit['physical_dtype'] = (
                                    target_structure.physical_dtype
                                )

                            if (
                                target_structure.declared_storage is not None
                                and source_structure.declared_storage is None
                            ):
                                _actual_inherit['storage'] = (
                                    target_structure.declared_storage
                                )

                            if (
                                target_structure.rank is not None
                                and source_structure.rank is None
                            ):
                                _actual_inherit['rank'] = target_structure.rank

                            if _actual_inherit:
                                revise_value_row(
                                    caller,
                                    int(actual.id),
                                    actual.dtype,
                                    actual.shape,
                                    target_structure.source,
                                    source_structure.source,
                                    physical=_actual_inherit,
                                )
                        # An actual that declares ``ssa_storage_view`` of its
                        # own id is the declared view, not the storage: its
                        # producer endpoint is the view's structural row
                        # (see ``ssa_view_structure``).
                        _declared_view = actual_accounting.get('ssa_storage_view')
                        _view_shape = (
                            tuple(_declared_view.get('view_shape') or ())
                            if isinstance(_declared_view, dict)
                            and _declared_view.get('storage_value_id') is not None
                            and int(_declared_view['storage_value_id'])
                            == int(actual.id)
                            else ()
                        )
                        source_structure, source_cell = function_value_structure(
                            caller, int(actual.id), book=book,
                            view_shape=_view_shape or None,
                        )
                        target_structure, target_cell = function_value_structure(
                            callee, int(formal.id), book=book,
                        )
                        # Optional payload formals transport the payload only;
                        # their companion presence is a separately declared feed.
                        source_paths = tuple(path for path, _ in source_structure.leaves())
                        target_paths = tuple(path for path, _ in target_structure.leaves())
                        if source_paths == target_paths:
                            binding = book.post(
                                CALL_EDGE,
                                (function_scope_of(callee), int(formal.id),
                                 function_scope_of(caller), int(actual.id)),
                                "argument", stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                                provenance=Derived((source_structure.source, target_structure.source)),
                                mode=Mode.CONCORD,
                            )
                            boundary_transport(
                                function_scope_of(caller),
                                (str(block.name), str(callee.name), int(position),
                                 int(actual.id), int(formal.id)),
                                source_cell, target_cell,
                                tuple((path, path) for path in source_paths),
                                bindings=(binding,), book=book,
                            )
    return changed


def _call_writes_argument(instruction, position: int) -> bool:
    """Read the call's exact physical output contract when it has one.

    ``output_ids`` records semantic publications in the caller's value
    namespace.  Repository tensor calls additionally carry
    ``ssa_output_argument``: the one argument the imported implementation
    physically writes.  Treating every semantic publication as a writable
    operand suppresses required read-only ABI conversions (a Boolean region
    capture feeding the double-backed ``where_double`` condition was the
    concrete failure).  The positional repository receipt is authoritative;
    older/source calls without one retain the identity-based convention.
    """
    output_position = instruction.attributes.get('ssa_output_argument')
    if output_position is not None:
        return int(output_position) == int(position)
    if int(position) >= len(instruction.args):
        return False
    argument_id = int(instruction.args[int(position)].id)
    return argument_id in set(map(
        int, instruction.attributes.get('output_ids', ()),
    ))


def _intern_unshadowed_formal_uses(functions):
    """Bind same-ID operands to their incumbent formal descriptor.

    Region planning can create lightweight capture occurrences before whole-
    program type settlement.  Once collision freshening has guaranteed that
    no instruction result shadows a formal ID, those occurrences name the
    formal's exact storage and must share its final physical descriptor.
    """
    count = 0
    for function in functions.values():
        formals = {int(value.id): value for value in function.args}
        produced = {
            int(instruction.res.id)
            for block in function.blocks.values()
            for instruction in block.instrs
            if instruction.res is not None
        }
        rebound_ids = set()
        for block in function.blocks.values():
            for instruction in block.instrs:
                rebound = []
                for argument in instruction.args:
                    value_id = int(argument.id)
                    formal = formals.get(value_id)
                    if (
                        formal is None
                        or value_id in produced
                        or argument is formal
                    ):
                        rebound.append(argument)
                        continue
                    # One storage identity may carry several shaped views.
                    # An occurrence that declares itself an exact view of
                    # this same storage (``b.reshape((-1, 1, 2))``) owns its
                    # extents: interning it to the formal silently restored
                    # ``b``'s own shape, so the broadcast conformed the wrong
                    # axes.  Adopt the formal's storage contract and keep the
                    # authored view shape.
                    declared_view = (argument.accounting or {}).get(
                        'ssa_storage_view'
                    )
                    exact_feed_dtype = (argument.accounting or {}).get(
                        'exact_region_feed_dtype'
                    )
                    if (
                        exact_feed_dtype
                        and str(argument.dtype) == str(exact_feed_dtype)
                    ):
                        # This occurrence is the concordance-owned typed view
                        # of the same storage at a region boundary. Replacing
                        # it with the storage formal would discard that view
                        # and recreate the identical change every round.
                        rebound.append(argument)
                        continue
                    view_shape = tuple(
                        (declared_view or {}).get('view_shape') or ()
                    )
                    if (
                        view_shape
                        and view_shape == tuple(argument.shape or ())
                        and tuple(formal.shape or ())
                        and prod(view_shape) == prod(tuple(formal.shape))
                    ):
                        rebound.append(SSAValue(
                            int(formal.id),
                            dtype=formal.dtype,
                            shape=view_shape,
                            device=formal.device,
                            accounting={
                                **dict(formal.accounting or {}),
                                'ssa_storage_view': dict(declared_view),
                            },
                        ))
                        continue
                    # Identity is already proven by the integer ID and lack
                    # of a shadowing producer.  The declared formal is the
                    # incumbent descriptor; do not merge stale occurrence
                    # accounting into it, especially frame-storage labels
                    # left from an earlier result projection.
                    rebound.append(formal)
                    rebound_ids.add(value_id)
                    count += 1
                instruction.args = rebound
        if rebound_ids:
            function.metadata['canonicalized_formal_use_ids'] = tuple(sorted(
                set(function.metadata.get('canonicalized_formal_use_ids', ()))
                | rebound_ids
            ))
    return count


def _repository_bool_byte_witnesses(formal, instructions):
    """Check the Boolean-byte kernel's exact typed address and full-byte truth read."""
    addresses = tuple(
        instruction for instruction in instructions
        if any(int(value.id) == int(formal.id) for value in instruction.args)
    )
    if len(addresses) != 1:
        return ()
    address, = addresses
    if (
        address.op != "GetElementPtr" or address.res is None
        or address.attributes.get("llvm_gep_element_type") != "bool"
        or int(address.args[0].id) != int(formal.id)
        or len(address.args) != 2
    ):
        return ()
    loads = tuple(
        instruction for instruction in instructions
        if any(int(value.id) == int(address.res.id) for value in instruction.args)
    )
    if len(loads) != 1:
        return ()
    load, = loads
    if load.op != "Load" or load.res is None or load.res.dtype != "int8" or len(load.args) != 1:
        return ()
    consumers = tuple(
        instruction for instruction in instructions
        if any(int(value.id) == int(load.res.id) for value in instruction.args)
    )
    if len(consumers) != 1:
        return ()
    compare, = consumers
    if (
        compare.op != "Ne" or compare.res is None or compare.res.dtype != "bool"
        or compare.attributes.get("predicate") != "ne"
        or len(compare.args) != 2 or int(compare.args[0].id) != int(load.res.id)
    ):
        return ()
    zero_id = int(compare.args[1].id)
    zeroes = tuple(
        instruction for instruction in instructions
        if instruction.res is not None and int(instruction.res.id) == zero_id
    )
    if (
        len(zeroes) != 1 or zeroes[0].op != "Const"
        or zeroes[0].attributes.get("llvm_literal") != "i8 0"
        or compare.args[1].dtype != "int8"
    ):
        return ()
    return (zeroes[0].res, compare.res)


def _imported_pointer_formal(function, formal):
    origin = ((function.metadata.get('llvm_repository_kernel') or (None, {}))[1]
              .get(int(formal.id)))
    return (origin is not None and origin[1] == 'argument'
            and str(origin[2]).startswith('ptr '))


def _infer_pointer_storage(functions, native_storage=None):
    """Recover typed LLVM load/store contracts without changing pointer types.

    Program: every pointer formal typed by its Load/Store witnesses.  Wrong
    record: when the native storage-effects accelerator ran, its element
    types went into accounting with no ``ssa_value`` row, while the Python
    scan posted the same inference DERIVED from its witnesses -- one decision,
    two authorities depending on which implementation was installed.  Rule:
    the witness scan below is the one publisher; the accelerator's answer is
    a cross-check, and a disagreement refuses."""
    for function in functions.values():
        instructions = [instruction for block in function.blocks.values() for instruction in block.instrs]
        for formal in function.args:
            posted_formal = posted_ssa_value_fact(function, formal.id)
            imported_pointer = _imported_pointer_formal(function, formal)
            if (formal.dtype != 'ptr' and not imported_pointer) or (
                posted_formal is not None
                and posted_formal.physical_dtype is not None
            ):
                continue
            aliases = {int(formal.id)}
            alias_values = []
            changed = True
            while changed:
                changed = False
                for instruction in instructions:
                    if (instruction.op in {'GEP', 'GetElementPtr', 'getelementptr', 'PtrCast'}
                            and instruction.res is not None and instruction.args
                            and int(instruction.args[0].id) in aliases
                            and int(instruction.res.id) not in aliases):
                        aliases.add(int(instruction.res.id))
                        alias_values.append(instruction.res)
                        changed = True
            types = set()
            witnesses = []
            for instruction in instructions:
                dtype = None
                if instruction.op == 'Load' and instruction.args and int(instruction.args[0].id) in aliases and instruction.res is not None:
                    dtype = instruction.res.dtype
                    witnesses.append(instruction.res)
                elif instruction.op == 'Store' and len(instruction.args) >= 2 and int(instruction.args[1].id) in aliases:
                    dtype = instruction.args[0].dtype
                    witnesses.append(instruction.args[0])
                if dtype is not None:
                    types.add(dtype)
            # The int64-selector gather copies full rows with llvm.memcpy.
            # Its output has no Store witness.  An exact imported typed GEP
            # feeding that memcpy gives the physical element stride, while
            # the imported formal origin proves this is a pointer despite a
            # signature-specific resident dtype annotation.
            for instruction in instructions:
                if (instruction.op not in {'GEP', 'GetElementPtr', 'getelementptr'}
                        or instruction.res is None
                        or int(instruction.res.id) not in aliases):
                    continue
                element = instruction.attributes.get('llvm_gep_element_type')
                if element is None:
                    continue
                if any(
                    use.op == 'Call'
                    and str(use.attributes.get('callee', '')).startswith('llvm.memcpy.')
                    and any(int(arg.id) == int(instruction.res.id)
                            for arg in use.args[:2])
                    for use in instructions
                ):
                    types.add(str(element))
                    witnesses.append(instruction.res)
            native = (
                None if native_storage is None
                else native_storage.get((function.name, int(formal.id)))
            )
            if len(types) == 1 and 'ptr' not in types:
                inferred = next(iter(types))
                if native is not None and native != inferred:
                    from .identity_concordance import ConcordanceRefusal
                    raise ConcordanceRefusal(
                        'pointer storage inference disagrees with the native '
                        f'accelerator: function={function.name!r}, '
                        f'formal={int(formal.id)}, witnesses={inferred!r}, '
                        f'native={native!r}'
                    )
                if (
                    inferred == "int8" and imported_pointer and formal.dtype == "bool"
                    and function.name == "cast_bool_to_int64_values"
                    and formal is function.args[0]
                ):
                    truth_witnesses = _repository_bool_byte_witnesses(formal, instructions)
                    if truth_witnesses:
                        witnesses.extend(truth_witnesses)
                        inferred = "bool"
                # Rule: post first; accounting is a view.  The element type
                # read from the Load results / Store values over the formal's
                # alias set is revised onto the formal's row, DERIVED from the
                # formal's own cell, the alias-chain values' cells and the
                # witnessing Load/Store values' cells; the accounting is set
                # FROM that posted fact.  (The native-storage branch above
                # takes its element type from the accelerator, which names no
                # instruction cell: it cannot be posted here.)
                from .concordance_declarations import PHYSICAL_CALL_INPUT_ADAPTATION
                revise_ssa_value(
                    function, int(formal.id), dtype=formal.dtype,
                    shape=formal.shape,
                    stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                    sources=tuple(
                        ssa_value_identity_cell(function, value.id)
                        for value in (*alias_values, *witnesses)
                    ),
                    # Program: typed repository kernels (history_projection's
                    # binary_double / where_double / index_select_double
                    # pointer formals).  Wrong record: this revise carries
                    # only the inferred element type.  Rule: it posts the one
                    # field the Load/Store witnesses prove; the partial post
                    # MERGES over the recorded fact (rebuilt_ssa_value_fact),
                    # so storage/rank/arena the formal's row already records
                    # are carried.  The witnesses do not prove them: a
                    # pointer's storage kind and rank are the caller's span
                    # contract, delivered on the call edge by the shell's
                    # ProgramABI settlement, not by typed memory operations.
                    physical={'physical_dtype': inferred},
                )
                from .frame_identity_book import (
                    _frame_accounting_from_posted, _frame_physical_fields,
                )
                formal.accounting = _frame_accounting_from_posted(
                    {**dict(formal.accounting or {}),
                     'physical_dtype_provenance': 'typed_memory_operations'},
                    _frame_physical_fields(function, int(formal.id)),
                )
            elif native is not None:
                from .identity_concordance import ConcordanceRefusal
                raise ConcordanceRefusal(
                    'native accelerator typed a pointer formal its witnesses '
                    f'do not prove: function={function.name!r}, '
                    f'formal={int(formal.id)}, witnesses={sorted(types)!r}, '
                    f'native={native!r}'
                )


def scalar_region_formal(callee, formal):
    """Whether ``formal`` is a scalar value formal of a source-region integral,
    whose storage type is its own resident dtype.

    Program: ``_energy_time_limit``'s ``where(power > 0.0, power, ones)``
    region (planned_region_7) takes the comparison mask, value 53, whose
    ``ssa_value`` row records a rank-1 double span (shared by caller and
    region, one identity).  Wrong record: the scalar rule read the formal's
    resident ``shape`` -- ``()`` for a span whose extent is dynamic -- so the
    span was compared as a scalar ``bool`` against its own double buffer.
    Rule: the formal's posted rank decides; rank 0 is a scalar, a positive
    rank is storage.  Only a row that records no rank leaves the resident
    shape to decide (the unposted worklist ``ssa-physical-unposted``).
    """
    from .ssa_record_return_state import posted_ssa_value_fact

    if not callee.metadata.get('source_region_integral') or formal.dtype == 'ptr':
        return False
    fact = posted_ssa_value_fact(callee, int(formal.id))
    if fact is not None and fact.rank is not None:
        return int(fact.rank) == 0
    return not formal.shape


def scalar_region_storage_dtype(callee, formal):
    """The storage type of a scalar region formal: its posted physical row.

    Program: ``if bool(soft_channels.any().item()) or ...`` in
    ``step_with_dt_control_used``; planned region 13 takes ``.item()`` (286),
    a logical bool whose ``ssa_value`` row posts physical ``float64`` (an
    AbstractTensor bool is stored as 0.0/1.0), from the caller's ``.any()``
    (284), the same bool/float64.  Wrong record: the scalar-region rule
    read the formal's resident ``dtype`` (``bool``) as its storage type and
    compared it with the actual's physical ``float64``, refusing a call
    whose two sides' posted rows agree ("incompatible physical call
    inputs").  Rule: post first, accounting is a view.  A scalar region
    formal's storage type is the physical dtype its own row posts; only a
    row that posts none leaves its resident dtype to decide.
    """
    from .ssa_record_return_state import posted_ssa_value_fact

    fact = posted_ssa_value_fact(callee, int(formal.id))
    physical = None if fact is None else getattr(fact, 'physical_dtype', None)
    if physical not in (None, '', 'unknown'):
        return str(physical)
    return formal.dtype


def physical_call_input_conflicts(functions):
    """Collect the whole frontier before inference mutates any value types."""
    conflicts = []
    for caller in functions.values():
        for block in caller.blocks.values():
            for instruction in block.instrs:
                callee = functions.get(str(instruction.attributes.get('callee', '')))
                if (instruction.op not in {'Call', 'call'} or callee is None
                        or len(instruction.args) != len(callee.args)):
                    continue
                for actual, formal in zip(instruction.args, callee.args):
                    # A keyed mapping's own occurrence is a descriptor that
                    # names its length/keys/values slots, not physical storage
                    # (the backends treat it as structural); its dtype is the
                    # sequence convention's column-0 placeholder, never a
                    # buffer representation to reconcile at a call.
                    if any((value.accounting or {}).get('program_abi_storage') == 'keyed'
                           for value in (actual, formal)):
                        continue
                    # A typed pointer constrains its element representation;
                    # "ptr" itself is not a competing numerical dtype.
                    actual_type = (actual.accounting or {}).get('physical_dtype') or actual.dtype
                    formal_type = (formal.accounting or {}).get('physical_dtype') or formal.dtype
                    if scalar_region_formal(callee, formal):
                        formal_type = scalar_region_storage_dtype(callee, formal)
                    if (actual_type in {None, '', 'unknown', 'ptr'} or formal_type in {None, '', 'unknown', 'ptr'}
                            or actual_type == formal_type):
                        continue
                    if all((value.accounting or {}).get('physical_dtype')
                           or (value.accounting or {}).get('program_abi_storage')
                           for value in (actual, formal)):
                        conflicts.append((caller.name, int(actual.id), actual_type,
                                          callee.name, int(formal.id), formal_type))
    return tuple(conflicts)


def contracted_formals_disagree(functions):
    """Whether one caller value is bound to contracted formals of two types.

    ``physical_call_input_conflicts`` compares an actual with its formal, so
    it does not see linked frame storage whose own type is not settled yet.
    """
    wanted = {}
    for caller in functions.values():
        for block in caller.blocks.values():
            for instruction in block.instrs:
                callee = functions.get(str(instruction.attributes.get('callee', '')))
                if (instruction.op not in {'Call', 'call'} or callee is None
                        or len(instruction.args) != len(callee.args)):
                    continue
                for actual, formal in zip(instruction.args, callee.args):
                    accounting = formal.accounting or {}
                    storage = accounting.get('program_abi_storage')
                    formal_type = accounting.get('physical_dtype') or formal.dtype
                    if (storage == 'keyed' or formal_type in {None, '', 'unknown', 'ptr'}
                            or not (storage or accounting.get('physical_dtype'))):
                        continue
                    first = wanted.setdefault((caller.name, int(actual.id)), formal_type)
                    if first != formal_type:
                        return True
    return False


def _read_only_module_inputs(functions):
    """Encode existing SSA identities/operand occurrences, never infer effects.

    Opcode/base/Store roles and accepted physical call contracts are the SAME
    ones read by _read_only_feed. The native program owns all transitive alias
    closure, recursive-call closure and final effect-table writes.
    """
    identities = {}
    for function in functions.values():
        for value in chain(function.args, (value for block in function.blocks.values()
                for instruction in block.instrs for value in (*instruction.args, instruction.res)
                if value is not None)):
            identities.setdefault((function.name, int(value.id)), len(identities))
    blocked = [0] * len(identities)
    kinds, results, offsets, operands, formals, writes = [], [], [0], [], [], []
    active, memory_addresses, memory_dtypes = [], [], []
    dtype_ids = {'ptr': 1}
    for function in functions.values():
        interface = function.metadata.get('native_interface') or function.metadata.get('linked_piece_interface')
        if interface:
            for (owner, value_id), position in identities.items():
                if owner == function.name:
                    blocked[position] = int(not interface['read_only_arguments'].get(value_id, False))
        for block in function.blocks.values():
            for instruction in block.instrs:
                # View belongs to read-only address closure, NOT the narrower
                # existing pointer-storage closure. Keep these laws distinct.
                kinds.append(2 if instruction.op == 'View' else int(
                    instruction.op in {'GEP', 'GetElementPtr', 'getelementptr', 'PtrCast'}))
                active.append(int(not interface))
                results.append(-1 if instruction.res is None else identities[(function.name, int(instruction.res.id))])
                memory_address, memory_dtype = -1, None
                if instruction.op == 'Load' and instruction.args and instruction.res is not None:
                    memory_address = identities[(function.name, int(instruction.args[0].id))]
                    memory_dtype = instruction.res.dtype
                elif instruction.op == 'Store' and len(instruction.args) >= 2:
                    memory_address = identities[(function.name, int(instruction.args[1].id))]
                    memory_dtype = instruction.args[0].dtype
                memory_addresses.append(memory_address)
                if memory_dtype is None:
                    memory_dtypes.append(0)
                else:
                    dtype = memory_dtype
                    memory_dtypes.append(dtype_ids.setdefault(dtype, len(dtype_ids) + 1))
                callee = functions.get(str(instruction.attributes.get('callee', '')))
                matched = callee is not None and len(instruction.args) == len(callee.args)
                for index, argument in enumerate(instruction.args):
                    operands.append(identities[(function.name, int(argument.id))])
                    formal, write = -1, False
                    if instruction.op in {'Store', 'store'}:
                        write = index != 0
                    elif instruction.op in {'Call', 'call'}:
                        write = _call_writes_argument(instruction, index)
                        if not write and matched:
                            formal = identities[(callee.name, int(callee.args[index].id))]
                        elif not write:
                            output = instruction.attributes.get('ssa_output_argument')
                            write = output is None or int(output) == index
                    formals.append(formal if not interface else -1)
                    writes.append(int(write and not interface))
                offsets.append(len(operands))
    return tuple(identities), dict(n=len(identities), instruction_count=len(kinds), use_count=len(operands),
        blocked=blocked, kinds=kinds, results=results, argument_offsets=offsets, operands=operands,
        call_formals=formals, writes=writes, active=active,
        memory_addresses=memory_addresses, memory_dtypes=memory_dtypes,
        _dtype_names={code: dtype for dtype, code in dtype_ids.items()})


def _read_only_feed(
    function, value_id, functions=None, active=frozenset(), diagnostics=None,
):
    interface = function.metadata.get('native_interface') or function.metadata.get('linked_piece_interface')
    if interface:
        # Empty declaration blocks do not prove purity. Use the accepted
        # callee's exact per-formal effect summary, not a body walk.
        return interface['read_only_arguments'].get(int(value_id), False)
    if diagnostics is not None:
        diagnostics['queries'] += 1
        diagnostics['max_depth'] = max(
            diagnostics['max_depth'], len(active) + 1,
        )
        now = time.monotonic()
        if now >= diagnostics['next_report']:
            diagnostics['report'](
                'physical-call adaptation round '
                f"{diagnostics['round']} read-only walk: "
                f"queries={diagnostics['queries']} "
                f"instruction_scans={diagnostics['instruction_scans']} "
                f"cycle_edges={diagnostics['cycle_edges']} "
                f"max_depth={diagnostics['max_depth']} "
                f"current={function.name}:{int(value_id)}"
            )
            diagnostics['next_report'] = now + diagnostics['interval']
    identity = (function.name, int(value_id))
    if identity in active:
        if diagnostics is not None:
            diagnostics['cycle_edges'] += 1
        return True  # This path adds no new operation; other exits are still inspected.
    active = active | {identity}
    functions = functions or {}
    aliases = {int(value_id)}
    instructions = [instruction for block in function.blocks.values() for instruction in block.instrs]
    if diagnostics is not None:
        diagnostics['instruction_scans'] += len(instructions)
    changed = True
    while changed:
        changed = False
        for instruction in instructions:
            if (instruction.op in {'GEP', 'GetElementPtr', 'getelementptr', 'PtrCast', 'View'} and instruction.res is not None
                    and instruction.args and int(instruction.args[0].id) in aliases
                    and int(instruction.res.id) not in aliases):
                # ``heap[position] = target`` writes heap, not position.
                # Treating the GEP's index as an address alias marked this
                # scalar feed writable, blocked its numeric Cast, and made
                # the float-view region read int64 position 1 as ~5e-324.
                # The address/view aliases only its base (operand zero).
                aliases.add(int(instruction.res.id))
                changed = True
    for instruction in instructions:
        if instruction.res is not None and int(instruction.res.id) == int(value_id):
            return False
        uses = [index for index, value in enumerate(instruction.args) if int(value.id) in aliases]
        if not uses:
            continue
        if instruction.op in {'Store', 'store'}:
            # Store reads operand zero and writes through operand one.
            # ``status[0] = size`` in the compiler's graph-frontier kernel
            # needs an integer->float region-feed Cast for ``size``. Marking
            # its VALUE operand writable refused that conversion and left
            # the callee interpreting integer bytes as double. Only a path
            # into the destination is a write to this formal's storage.
            if any(position != 0 for position in uses):
                return False
            continue
        if instruction.op in {'Call', 'call'}:
            if any(
                _call_writes_argument(instruction, index)
                for index in uses
            ):
                return False
            callee = functions.get(str(instruction.attributes.get('callee', '')))
            if callee is not None and len(instruction.args) == len(callee.args):
                if any(not _read_only_feed(
                    callee, callee.args[index].id, functions, active,
                    diagnostics,
                ) for index in uses):
                    return False
                continue
            output = instruction.attributes.get('ssa_output_argument')
            if output is None or int(output) in uses:
                return False
    return True


# ---------------------------------------------------------------------------
# Numeric conversion contract.
#
# Numeric conversions are semantic operations. Backends implement the selected
# contract; they do not choose rounding, overflow, or narrowing behavior.
#
# Modes:
#
#   compute
#       Conventional machine-numeric behavior. Nearest rounding resolves exact
#       ties to even.
#
#   scientific
#       Conventional magnitude-preserving decimal/scientific rounding.
#       Nearest rounding resolves exact ties away from zero.
#
#   stochastic
#       Nearest rounding away from a boundary. Exact midpoint collisions are
#       resolved by the Pigeon stochastic/stoichiometric decider so no fixed
#       parity or directional ownership is imposed on the discontinuity.
#
# This definition belongs eventually in the numeric contract/concordance layer.
# The call adapter consumes the contract and materializes its required SSA.
# ---------------------------------------------------------------------------

_NUMERIC_CONVERSION_MODES = {
    "compute": {
        "float_to_integer_rounding": "nearest_even",
        "float_precision_rounding": "nearest_even",
        "overflow": "trap",
        "integer_narrowing": "trap",
        "signedness": "preserve",
        "implicit_conversion": "allow",
        "integer_arithmetic": "python_exact",
        "transcendentals": "backend_intrinsic",
        "float_arithmetic": "fast",
    },

    "scientific": {
        "float_to_integer_rounding": "nearest_away_from_zero",
        "float_precision_rounding": "nearest_away_from_zero",
        "overflow": "trap",
        "integer_narrowing": "trap",
        "signedness": "preserve",
        "implicit_conversion": "allow",
        "integer_arithmetic": "python_exact",
        "transcendentals": "signal_cores",
        "float_arithmetic": "strict",
    },

    "stochastic": {
        "float_to_integer_rounding": "pigeon_stochastic",
        "float_precision_rounding": "pigeon_stochastic",
        "overflow": "trap",
        "integer_narrowing": "trap",
        "signedness": "preserve",
        "implicit_conversion": "allow",
        "integer_arithmetic": "python_exact",
        "transcendentals": "signal_cores",
        "float_arithmetic": "strict",
    },
}


_DEFAULT_NUMERIC_MODE = "compute"


def active_numeric_mode() -> str:
    """The mode the contract accessors read when not told one."""

    return _DEFAULT_NUMERIC_MODE


@contextlib.contextmanager
def numeric_mode_scope(mode: str):
    """Compile everything inside this scope under numeric ``mode``.

    The accessors (``integer_arithmetic_policy``, ``transcendental_policy``,
    ...) read the active mode at the moment a pass asks, many layers below
    whoever chose it -- the same ambient-scope shape as
    ``ir_identities.two_product_flavor_scope``.
    """

    global _DEFAULT_NUMERIC_MODE
    if mode not in _NUMERIC_CONVERSION_MODES:
        raise ValueError(f"unknown numeric conversion mode {mode!r}")
    held = _DEFAULT_NUMERIC_MODE
    _DEFAULT_NUMERIC_MODE = str(mode)
    try:
        yield
    finally:
        _DEFAULT_NUMERIC_MODE = held

#: ``integer_arithmetic``: what an int result that leaves int64 means.
#: ``python_exact`` -- Python's ``int``: the native op is overflow-checked and
#: never returns a wrapped value.  ``wrap`` -- two's-complement int64, as
#: NumPy computes it: no check.  One field for scalars and tensor lanes.
_INTEGER_ARITHMETIC_POLICIES = ("python_exact", "wrap")


def integer_arithmetic_policy(mode=None):
    """The numeric contract's ``integer_arithmetic`` for ``mode``."""

    try:
        contract = _NUMERIC_CONVERSION_MODES[mode or _DEFAULT_NUMERIC_MODE]
    except KeyError:
        raise ValueError(f"unknown numeric conversion mode {mode!r}")
    policy = contract["integer_arithmetic"]
    if policy not in _INTEGER_ARITHMETIC_POLICIES:
        raise ValueError(
            f"integer_arithmetic must be one of {_INTEGER_ARITHMETIC_POLICIES}, "
            f"got {policy!r}"
        )
    return policy


#: ``transcendentals``: what computes a float ``math.exp``/``log``/
#: ``sin``/... in native code, scalar or elementwise over a tensor/span
#: (``ir_identities.scalarize_elementwise_transcendentals``).  ``signal_cores`` (``scientific``,
#: ``stochastic``) -- the repository's own correctly rounded route:
#: ``signal_symbolic`` proofs materialised as wide SSA by
#: ``ir_identities.WideExpansionEmitter`` and collapsed to one double
#: (``ir_identities.lower_transcendentals_to_signal_cores``); an op with no
#: core is refused by name.  ``backend_intrinsic`` (``compute``) -- each
#: backend's own math library: C libm, ``llvm.*``/libm calls, gfortran
#: intrinsics (never the 1e-6 sine table).  A rounding contract of
#: scientific or stricter cannot use a language intrinsic; only compute
#: may, and only under a work contract that does not require the cores
#: (``WorkContract.transcendentals``; ``deploy`` requires them).  Any
#: other value refuses by name.
#: ``float_arithmetic``: what the native toolchain may assume about float
#: arithmetic in code it builds for this contract.  ``fast`` (``compute``) --
#: reassociation, contraction to FMA, reciprocal and signed-zero freedom, so
#: reductions vectorize and products fuse; infinities and NaN stay honored
#: (finite-math is NOT assumed: kernels start reductions at -inf and masks
#: may carry inf).  ``strict`` (``scientific``, ``stochastic``) -- IEEE order
#: as written.  Any other value refuses by name.
_FLOAT_ARITHMETIC_POLICIES = ("fast", "strict")


def float_arithmetic_policy(mode=None):
    """The numeric contract's ``float_arithmetic`` for ``mode``."""

    try:
        contract = _NUMERIC_CONVERSION_MODES[mode or _DEFAULT_NUMERIC_MODE]
    except KeyError:
        raise ValueError(f"unknown numeric conversion mode {mode!r}")
    policy = contract["float_arithmetic"]
    if policy not in _FLOAT_ARITHMETIC_POLICIES:
        raise ValueError(
            f"float_arithmetic must be one of {_FLOAT_ARITHMETIC_POLICIES}, "
            f"got {policy!r}"
        )
    return policy


_TRANSCENDENTAL_POLICIES = ("signal_cores", "backend_intrinsic")


def transcendental_policy(mode=None):
    """The numeric contract's ``transcendentals`` for ``mode``."""

    try:
        contract = _NUMERIC_CONVERSION_MODES[mode or _DEFAULT_NUMERIC_MODE]
    except KeyError:
        raise ValueError(f"unknown numeric conversion mode {mode!r}")
    policy = contract["transcendentals"]
    # The work contract may require the cores whatever the mode: ``deploy``
    # does (owner, 2026-12-09), so a deploy build never leaves a float
    # transcendental on the host's math library, on any lane.
    from .work_contract import active_contract

    if active_contract().transcendentals == "signal_cores":
        policy = "signal_cores"
    if policy not in _TRANSCENDENTAL_POLICIES:
        raise ValueError(
            f"transcendentals must be one of {_TRANSCENDENTAL_POLICIES}, "
            f"got {policy!r}"
        )
    return policy


#: ``integer_narrowing``: what an int stored into, or converted to, an
#: integer layout that cannot hold it means.  ``trap`` -- the native module
#: reports ``native_faults.INT_OVERFLOW`` (Python's int never changes value
#: on the way into a slot).  ``wrap`` -- the slot keeps the low bits.
_INTEGER_NARROWING_POLICIES = ("trap", "wrap")


def integer_narrowing_policy(mode=None):
    """The numeric contract's ``integer_narrowing`` for ``mode``."""

    try:
        contract = _NUMERIC_CONVERSION_MODES[mode or _DEFAULT_NUMERIC_MODE]
    except KeyError:
        raise ValueError(f"unknown numeric conversion mode {mode!r}")
    policy = contract["integer_narrowing"]
    if policy not in _INTEGER_NARROWING_POLICIES:
        raise ValueError(
            f"integer_narrowing must be one of {_INTEGER_NARROWING_POLICIES}, "
            f"got {policy!r}"
        )
    return policy


def _numeric_conversion_attributes(
    source_dtype,
    target_dtype,
    *,
    mode=_DEFAULT_NUMERIC_MODE,
):
    """Return the numeric semantics for one conversion edge.

    This is the current contract-selection surface. It should eventually read
    the numeric contract recorded for the exact conversion edge from
    concordance rather than selecting a module default here.
    """

    try:
        contract = _NUMERIC_CONVERSION_MODES[mode]
    except KeyError:
        raise ValueError(f"unknown numeric conversion mode {mode!r}")

    source = str(source_dtype)
    target = str(target_dtype)

    source_float = source.startswith("float")
    target_float = target.startswith("float")

    if source_float and not target_float:
        return {
            "numeric_conversion": True,
            "numeric_mode": mode,
            "conversion_kind": "float_to_integer",
            "rounding": contract["float_to_integer_rounding"],
            "overflow": contract["overflow"],
        }

    if source_float and target_float:
        return {
            "numeric_conversion": True,
            "numeric_mode": mode,
            "conversion_kind": "float_precision",
            "rounding": contract["float_precision_rounding"],
            "overflow": contract["overflow"],
        }

    if not source_float and target_float:
        return {
            "numeric_conversion": True,
            "numeric_mode": mode,
            "conversion_kind": "integer_to_float",
            "rounding": contract["float_precision_rounding"],
            "overflow": contract["overflow"],
        }

    return {
        "numeric_conversion": True,
        "numeric_mode": mode,
        "conversion_kind": "integer_conversion",
        "overflow": contract["integer_narrowing"],
        "signedness": contract["signedness"],
    }

def _range_proven_integer_edge(caller, instruction, actual, source_dtype, target_dtype):
    """Whether an int64 actual enters a wider integer formal losing nothing.

    Program: Token Orchard's ``intern_preflighted_batch`` passes the
    caller-supplied ``(fingerprint_hi, fingerprint_lo)`` to
    ``_intern_validated_span`` after ``if fingerprint_hi < 0 or
    fingerprint_hi > U64_MAX ...: raise`` (corpus c795).  The callee's
    members settle uint64 from every actual reaching them; the caller's own
    value stays int64 (it is compared before the guard).  Rule: int64 into
    int128 always holds; int64 into uint64 holds exactly where the actual's
    interval AT this callsite (``guarded_call_actual_range``, or its own
    ``source_int_range_concordance`` row) is non-negative.  Anything else
    is not converted here and stays a named conflict.
    """
    if str(source_dtype) != 'int64' or str(target_dtype) not in {'uint64', 'int128'}:
        return False
    if str(target_dtype) == 'int128':
        return True
    from .concordance_declarations import GUARDED_CALL_ACTUAL_RANGE, SOURCE_INT_RANGE
    book = current_identity_book()
    callsite = instruction.attributes.get('plan_callsite_id')
    scopes = tuple(scope for scope in (
        caller.metadata.get('source_numeric_scope'),
        caller.metadata.get('authored_function_identity'),
    ) if scope is not None)
    for scope in scopes:
        scope = tuple(scope) if isinstance(scope, list) else scope
        rows = ((SOURCE_INT_RANGE, (scope, int(actual.id))),)
        if callsite is not None:
            rows = ((GUARDED_CALL_ACTUAL_RANGE, (scope, int(callsite), int(actual.id))), *rows)
        for page, row in rows:
            interval = book.page(page).latest(row)
            if interval is not None and type(interval[0]) is int:
                return int(interval[0]) >= 0
    return False


def _adapt_physical_call_inputs_round(
    functions, *, progress=None, round_index=0,
    defer_unsettled_region_call_results=False,
    call_records=None,
) -> int:
    """Perform one ordered physical-call adaptation round.

    Regions precede physical record layout discovery. Tensor backends may also
    represent logical Boolean values in double buffers. Convert at these value
    boundaries rather than changing the shared caller storage representation.
    """
    from .source_evidence_resolver import (
        PhysicalLayoutEvidence, require_physical_layout,
    )
    from .ssa_record_return_state import function_scope_of, ssa_block_identity_cell
    report = progress or (lambda _message: None)
    started = time.monotonic()
    report(
        f'physical-call adaptation round {round_index} start: '
        f'functions={len(functions)}'
    )
    # Formal interning must precede the exact feed view.  The reverse order
    # let interning immediately replace three freshly concorded region-feed
    # occurrences with their physical-storage formal on every round.  The
    # round reported three changes but ended in the state in which it began.
    _intern_unshadowed_formal_uses(functions)
    report(
        f'physical-call adaptation round {round_index}: formal uses interned; '
        f'elapsed={time.monotonic() - started:.1f}s'
    )
    region_changes = []
    count = _concord_exact_region_feed_dtypes(
        functions,
        region_changes,
        defer_unsettled_region_call_results=(
            defer_unsettled_region_call_results
        ),
    )
    report(
        f'physical-call adaptation round {round_index}: exact region feeds '
        f'settled; changes={count}; changed_rows={region_changes[:8]!r}; '
        f'elapsed={time.monotonic() - started:.1f}s'
    )
    from .native_compiler_accelerators import READ_ONLY_MODULE, compiler_accelerators, load_storage_effects_accelerator
    effect_provider = compiler_accelerators.resolve(READ_ONLY_MODULE)
    if effect_provider.tier != 'native':
        installed = load_storage_effects_accelerator()
        if installed is not None:
            effect_provider = installed
    native_effects, native_storage = (effect_provider.run(functions, include_storage_types=True)
        if effect_provider.tier == 'native' else (None, None))
    _infer_pointer_storage(functions, native_storage)
    report(
        f'physical-call adaptation round {round_index}: pointer storage '
        f'inferred; elapsed={time.monotonic() - started:.1f}s'
    )
    diagnostics = {
        'report': report,
        'round': int(round_index),
        'interval': 5.0,
        'next_report': time.monotonic() + 5.0,
        'queries': 0,
        'instruction_scans': 0,
        'cycle_edges': 0,
        'max_depth': 0,
        'call_operands': 0,
    }
    if native_effects is not None:
        report(f'physical-call adaptation round {round_index}: native whole-module effects; '
               f'values={len(native_effects)}; provider={effect_provider.name}')

    def read_only(function, value_id):
        if native_effects is not None:
            return native_effects[(function.name, int(value_id))]
        return _read_only_feed(function, value_id, functions, diagnostics=diagnostics)

    for caller in functions.values():
        from .ssa_record_return_state import accepted_ssa_component
        if accepted_ssa_component(caller):
            continue
        caller_formals = {int(value.id): value for value in caller.args}
        unsettled_call_result_ids = {
            int(value_id)
            for owner_block in caller.blocks.values()
            for owner_instruction in owner_block.instrs
            if owner_instruction.op in {'Call', 'call'}
            for value_id in (
                *tuple(owner_instruction.attributes.get('output_ids', ())),
                *(() if owner_instruction.res is None else (
                    int(owner_instruction.res.id),
                )),
            )
        }
        for block_name, block in caller.blocks.items():
            rewritten = []
            for instruction in block.instrs:
                callee_name = str(instruction.attributes.get('callee', ''))
                callee = functions.get(callee_name)
                if (
                    instruction.op in {'Call', 'call'}
                    and callee_name == 'broadcast_double'
                    and instruction.args
                ):
                    source = instruction.args[0]
                    source_dtype = (
                        (source.accounting or {}).get('physical_dtype')
                        or source.dtype
                    )
                    if (
                        not tuple(source.shape or ())
                        and str(source_dtype).casefold() in {
                            'bool', 'i1', 'int', 'int32', 'int64', 'long',
                            'float32',
                        }
                    ):
                        # Opaque pointers do not carry the authored kernel's
                        # pointee type. `broadcast_double` position zero is a
                        # double buffer, so a scalar integer actual requires
                        # a value conversion after whole-program type
                        # settlement; passing its pointer directly is byte
                        # reinterpretation (integer 1 becomes 5e-324).
                        # Rule: post first; accounting is a view.  Minted with
                        # its physical record, DERIVED from the source's cell.
                        converted_id = mint_ssa_value(caller, CONTROL_CAST, (source,),
                            dtype='float64', stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                            physical={'physical_dtype': 'float64',
                                'device': source.device})
                        converted = SSAValue(
                            converted_id,
                            dtype='float64', shape=(), device=source.device,
                            accounting={
                                'physical_dtype': posted_ssa_value_fact(
                                    caller, converted_id).physical_dtype,
                                'kernel_input_conversion': (
                                    caller.name, int(source.id),
                                    'broadcast_double', 0,
                                ),
                            },
                        )
                        rewritten.append(Instr(
                            'Cast', [source], converted,
                            attributes={
                                'source_dtype': str(source_dtype),
                                'target_dtype': 'float64',
                                'concordant_kernel_input_conversion': True,
                            },
                        ))
                        instruction.args[0] = converted
                        conversion = {
                            'source_id': int(source.id),
                            'converted_id': int(converted.id),
                            'source_dtype': str(source_dtype),
                            'target_dtype': 'float64',
                            'callee': 'broadcast_double',
                            'operand_position': 0,
                            'block': str(block_name),
                            'consumer_id': (
                                None if instruction.res is None
                                else int(instruction.res.id)
                            ),
                        }
                        caller.metadata['kernel_input_conversions'] = (
                            *tuple(caller.metadata.get(
                                'kernel_input_conversions', (),
                            )),
                            conversion,
                        )
                        page = current_identity_book().page(
                            'kernel_input_conversion'
                        )
                        row = (
                            str(caller.name), str(block_name),
                            conversion['consumer_id'], 0,
                        )
                        current_identity_book().post(KERNEL_INPUT_CONVERSION, row, (
                            int(source.id), int(converted.id),
                            str(source_dtype), 'float64',
                            'broadcast_double',
                        ), stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                            provenance=Derived(identity_cells(caller, source, converted)),
                            mode=Mode.REVISE)
                        count += 1
                if (instruction.op in {'Call', 'call'} and callee is not None
                        and len(instruction.args) == len(callee.args)):
                    for index, (actual, formal) in enumerate(zip(instruction.args, callee.args)):
                        formal_physical_cells = ()
                        diagnostics['call_operands'] += 1
                        if (
                            defer_unsettled_region_call_results
                            and callee.metadata.get('source_region_integral')
                            and int(actual.id) in unsettled_call_result_ids
                        ):
                            # Result settlement owns this edge.  Adapting its
                            # provisional cut-time dtype first stamps a
                            # physical contract which the exact callee result
                            # can no longer revise.  Other region feeds still
                            # adapt normally in this early transaction.
                            continue
                        accounting = {**dict(actual.accounting or {}),
                            **dict((caller_formals.get(int(actual.id), actual).accounting or {}))}
                        scalar_region = scalar_region_formal(callee, formal)
                        if (accounting.get('program_abi_parameter')
                                and accounting.get('physical_dtype')
                                and accounting.get('program_abi_storage') in {
                                    'scalar', 'span',
                                }):
                            # Program: root(xs: list[float]) calling helper(xs)
                            # in test_physical_call_input_evidence. The old
                            # call-width choice trusted resident accounting;
                            # the same formal and generated descriptor feed
                            # have exact SSA physical rows. Read those rows
                            # before choosing any numeric call conversion.
                            physical = require_physical_layout(
                                function_scope_of(caller), int(actual.id),
                                function_block=ssa_block_identity_cell(caller, block_name),
                            )
                            if not isinstance(physical, PhysicalLayoutEvidence):
                                from .identity_concordance import ConcordanceRefusal
                                raise ConcordanceRefusal(
                                    'physical-call-input-unproven: '
                                    f'{caller.name} value {int(actual.id)}: '
                                    f'{physical.missing}'
                                )
                            source_dtype = physical.physical_dtype
                        else:
                            source_dtype = accounting.get('physical_dtype') or actual.dtype
                        if scalar_region:
                            target_dtype = scalar_region_storage_dtype(callee, formal)
                        elif ((formal.accounting or {}).get('program_abi_parameter')
                              and (formal.accounting or {}).get('physical_dtype')
                              and (formal.accounting or {}).get('program_abi_storage')
                              in {'scalar', 'span'}):
                            # Program: root(xs: list[float]) calls helper(xs)
                            # in test_physical_call_input_evidence. The helper
                            # formal's target width is posted on its own SSA
                            # row from VALUE_TYPE_ABI; resident accounting is
                            # only a view of that physical contract.
                            # A linked _read_header(packet) formal 2 has its
                            # int64 span SSA/ABI proof in the accepted leaf's
                            # retained book.  Read that exact owner and cite
                            # every physical cause into this caller's book.
                            from .ssa_record_return_state import accepted_ssa_component
                            accepted_ssa_component(callee)
                            formal_book, formal_digest = _frame_owner_book(callee)
                            formal_physical = require_physical_layout(
                                function_scope_of(callee), int(formal.id),
                                book=formal_book, function_block=ssa_block_identity_cell(
                                    callee, callee.metadata.get("entry_block") or "entry", book=formal_book,
                                ),
                            )
                            if not isinstance(formal_physical, PhysicalLayoutEvidence):
                                from .identity_concordance import ConcordanceRefusal
                                raise ConcordanceRefusal(
                                    'physical-call-formal-unproven: '
                                    f'{callee.name} value {int(formal.id)}: '
                                    f'{formal_physical.missing}'
                                )
                            formal_physical_cells = tuple(dict.fromkeys(
                                _frame_cite(formal_book, cell, formal_digest)
                                for cell in (
                                    formal_physical.subject_cell,
                                    *formal_physical.proof_cells,
                                )
                            ))
                            target_dtype = formal_physical.physical_dtype
                        else:
                            target_dtype = (formal.accounting or {}).get('physical_dtype')
                        source_numeric_dtype = _numeric_physical_name(source_dtype)
                        target_numeric_dtype = _numeric_physical_name(target_dtype)
                        # A generated scalar (most importantly a loop-carried
                        # induction value) may feed an authored tensor helper
                        # whose scalar formal is consumed in the tensor's
                        # numerical dtype.  The call edge is then a VALUE
                        # conversion, not permission to reinterpret the
                        # integer's bytes as a double.  Physical/program ABI
                        # storage remains immutable and follows the stricter
                        # region rule below.
                        logical_pointer_scalar_conversion = bool(
                            not actual.shape
                            and not accounting.get('program_abi_storage')
                            and not accounting.get('physical_dtype')
                            and int(actual.id) not in caller_formals
                            and int(accounting.get('program_abi_rank') or 0) == 0
                            and int(accounting.get('ssa_call_rank') or 0) == 0
                            and accounting.get('program_abi_storage') not in {'span', 'table', 'keyed'}
                            and not accounting.get('sequence_arena')
                            and 'sequence_row_shape' not in accounting
                            and formal.dtype == 'ptr'
                            and source_numeric_dtype is not None
                            and target_numeric_dtype is not None
                            and source_numeric_dtype != target_numeric_dtype
                            and not _call_writes_argument(instruction, index)
                            and read_only(callee, formal.id)
                        )
                        # Authored `array[2] = False` produces a local bool
                        # Const, not a caller formal or an explicitly physical
                        # slot. The pointer contract still requires a VALUE
                        # conversion to its inferred double element type;
                        # without it C/LLVM read eight bytes from a bool slot.
                        sequence_arena_by_reference = bool(
                            accounting.get('sequence_arena')
                        )
                        if sequence_arena_by_reference:
                            book = current_identity_book()
                            storage_row = (
                                str(caller.name), int(actual.id),
                            )
                            if book.latest_ref(
                                CALL_INPUT_STORAGE, storage_row,
                            ) is None:
                                actual_cell = ssa_value_identity_cell(
                                    caller, int(actual.id), book=book,
                                )
                                if actual_cell is not None:
                                    book.post(
                                        CALL_INPUT_STORAGE,
                                        storage_row,
                                        'sequence_arena_by_reference',
                                        stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                                        provenance=Derived((actual_cell,)),
                                        mode=Mode.CONCORD,
                                    )
                        logical_scalar_conversion = bool(
                            not actual.shape
                            and not formal.shape
                            and formal.dtype != 'ptr'
                            and not accounting.get('program_abi_storage')
                            and not accounting.get('physical_dtype')
                            # A sequence arena (a record's list column) is
                            # storage passed by reference, not a scalar value.
                            and not sequence_arena_by_reference
                            and source_numeric_dtype is not None
                            and _numeric_physical_name(formal.dtype) is not None
                            and source_numeric_dtype != _numeric_physical_name(formal.dtype)
                            and not _call_writes_argument(instruction, index)
                            and read_only(callee, formal.id)
                        )
                        # A float32 SPAN is stored as float32 (its own storage
                        # class), so an actual of that kind has physical storage
                        # a double-backed formal cannot read in place.
                        float32_span = bool(
                            tuple(actual.shape or ())
                            and source_numeric_dtype == 'float32'
                        )
                        pointer_formal = formal.dtype == 'ptr' or _imported_pointer_formal(callee, formal)
                        # A retained comparison can feed both a kernel pointer
                        # and a typed tensor formal (e.g. the saved ReLU mask
                        # passed to bw_mul). Both need the same elementwise
                        # value conversion. Keep the producer's bool storage.
                        mask_to_float_span = (
                            source_numeric_dtype == 'bool'
                            and target_numeric_dtype in {'float32', 'float64'}
                            and actual.dtype == 'bool' and formal.dtype == target_numeric_dtype
                            and accounting.get('program_abi_storage') == 'span'
                            and (formal.accounting or {}).get('program_abi_storage') == 'span'
                            and bool(actual.shape)
                            and actual.shape == formal.shape
                            and all(isinstance(n, int) and n > 0 for n in actual.shape)
                        )
                        physical_conversion = not (
                            not (accounting.get('program_abi_storage') or accounting.get('physical_dtype')
                                 or int(actual.id) in caller_formals or float32_span)
                            or (source_numeric_dtype == target_numeric_dtype
                                if source_numeric_dtype is not None and target_numeric_dtype is not None
                                else source_dtype == target_dtype)
                            or (not scalar_region and not pointer_formal
                                and actual.dtype != formal.dtype and not mask_to_float_span)
                            or (scalar_region and actual.shape)
                            or (not actual.shape and (accounting.get('program_abi_storage') == 'span'
                                or int(accounting.get('program_abi_rank') or 0) > 0))
                            or _call_writes_argument(instruction, index)
                            or not read_only(callee, formal.id)
                        )
                        proven_integer_edge = (
                            not actual.shape and not formal.shape
                            and not _call_writes_argument(instruction, index)
                            and read_only(callee, formal.id)
                            and _range_proven_integer_edge(
                                caller, instruction, actual,
                                source_dtype, formal.dtype,
                            )
                        )
                        # Program: the Studio response shader's ``cosine_dir(
                        # float u, ...)`` (``u: 'float32'``) reached by a
                        # float64 actual; the test ``main(x: float) ->
                        # f(x)`` with ``f(u: 'float32')``.  Wrong record: an
                        # actual with a physical (contract) dtype passed BY
                        # VALUE to a narrower declared scalar formal met no
                        # rule -- the physical rule excludes by-value formals
                        # of another dtype, the logical rule excludes
                        # physical actuals -- and was refused ("incompatible
                        # physical call inputs").  Rule: the actual's storage
                        # stays immutable; the formal receives a converted
                        # VALUE, as the numeric contract's
                        # ``implicit_conversion`` allows, rounded by its
                        # ``float_precision_rounding`` (and integer
                        # narrowing by ``integer_narrowing``).
                        declared_scalar_value_conversion = bool(
                            not actual.shape
                            and not formal.shape
                            and formal.dtype != 'ptr'
                            # A formal with a physical contract of its own
                            # (an authored callee's ``physical_dtype``) is
                            # judged by the physical rule above; this rule
                            # is for a formal whose width is its declaration.
                            and not (formal.accounting or {}).get('physical_dtype')
                            and (accounting.get('program_abi_storage') == 'scalar'
                                 or accounting.get('physical_dtype'))
                            and int(accounting.get('program_abi_rank') or 0) == 0
                            and not sequence_arena_by_reference
                            and source_numeric_dtype is not None
                            and _numeric_physical_name(formal.dtype) is not None
                            and source_numeric_dtype != _numeric_physical_name(formal.dtype)
                            and not _call_writes_argument(instruction, index)
                            and read_only(callee, formal.id)
                        )
                        if proven_integer_edge:
                            target_dtype = formal.dtype
                        elif not (logical_scalar_conversion or logical_pointer_scalar_conversion
                                  or physical_conversion or declared_scalar_value_conversion):
                            continue
                        if declared_scalar_value_conversion and not physical_conversion:
                            target_dtype = formal.dtype
                        # Only numerical scalar representation changes belong
                        # here. Records, references and string tokens are not
                        # interchangeable numerical values.
                        if logical_scalar_conversion:
                            target_dtype = formal.dtype
                        if not proven_integer_edge and (
                                source_numeric_dtype is None
                                or _numeric_physical_name(target_dtype) is None):
                            continue
                        # Program: ``ys = [n]; ys.append(n * 0.5); ys[1]``
                        # (c265).  Wrong record: the append helper's row
                        # formal was int64 (the arena's first row), so the
                        # float actual was cast to int64 here and the row
                        # read 0 for 0.5 (clean audit).  Python never turns a
                        # float into an int implicitly.  Rule: a call input
                        # conversion from a floating actual to an integer or
                        # bool formal is refused by name, never cast.
                        # Numeric conversion semantics are selected by the
                        # numeric contract and materialized explicitly in SSA.
                        numeric_policy = _numeric_conversion_attributes(
                            source_dtype,
                            target_dtype,
                        )

                        conversion_source = actual
                        conversion_op = 'Cast'

                        if (
                            str(source_dtype).startswith('float')
                            and str(target_dtype) in {'int32', 'int64'}
                        ):
                            rounding_op = {
                                'nearest_even': 'RoundNearestEven',
                                'nearest_away_from_zero': 'RoundNearestAway',
                                'pigeon_stochastic': 'RoundStochastic',
                            }[numeric_policy['rounding']]

                            rounded_id = mint_ssa_value(
                                caller,
                                CONTROL_CAST,
                                (
                                    actual,
                                    ssa_value_identity_cell(
                                        callee, formal.id,
                                    ),
                                ),
                                dtype=source_dtype,
                                shape=actual.shape,
                                stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                                physical={
                                    'physical_dtype': source_dtype,
                                    'device': actual.device,
                                },
                            )

                            rounded_fact = posted_ssa_value_fact(
                                caller, rounded_id,
                            )

                            rounded = SSAValue(
                                rounded_id,
                                dtype=source_dtype,
                                shape=actual.shape,
                                device=actual.device,
                                accounting={
                                    'physical_dtype':
                                        rounded_fact.physical_dtype,
                                },
                            )

                            rewritten.append(
                                Instr(
                                    rounding_op,
                                    [actual],
                                    rounded,
                                    attributes=numeric_policy,
                                )
                            )

                            conversion_source = rounded
                            conversion_op = 'FpToSi'
                        # Shape is retained; a span conversion is elementwise.
                        # These six energy-helper conversions used to mint
                        # outside the book. The source value and the exact
                        # callee formal are the causes of this ABI conversion.
                        # Rule: post first; accounting is a view.  The converted
                        # value is minted WITH its physical record (the target
                        # dtype, the actual's device) DERIVED from the actual's
                        # cell and the callee formal's cell; its accounting is
                        # set FROM that posted fact.
                        converted_id = mint_ssa_value(
                            caller,
                            CONTROL_CAST,
                            (
                                conversion_source,
                                _frame_value_cell(callee, formal.id),
                                *formal_physical_cells,
                            ),
                            dtype=target_dtype,
                            shape=actual.shape,
                            stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                            physical={
                                'physical_dtype': target_dtype,
                                'device': actual.device,
                            },
                        )
                        converted_fact = posted_ssa_value_fact(
                            caller, converted_id,
                        )
                        converted = SSAValue(
                            converted_id,
                            dtype=target_dtype,
                            shape=actual.shape,
                            device=actual.device,
                            accounting={
                                'physical_dtype':
                                    converted_fact.physical_dtype,
                                'call_input_conversion': (
                                    caller.name,
                                    int(actual.id),
                                    callee.name,
                                    int(formal.id),
                                ),
                                'call_input_conversion_kind': (
                                    'read_only_scalar_numeric'
                                    if (
                                        logical_scalar_conversion
                                        or logical_pointer_scalar_conversion
                                    )
                                    else 'physical_region'
                                ),
                            },
                        )
                        conversion_attributes = {
                            'target_dtype': target_dtype,
                            'source_dtype': source_dtype,
                            **_numeric_conversion_attributes(
                                source_dtype,
                                target_dtype,
                            ),
                        }
                        if logical_scalar_conversion or logical_pointer_scalar_conversion:
                            conversion_attributes['concordant_call_input_conversion'] = True
                        else:
                            conversion_attributes['physical_region_input_conversion'] = True
                        rewritten.append(Instr(
                            conversion_op,
                            [conversion_source],
                            converted,
                            attributes=conversion_attributes,
                        ))
                        instruction.args[index] = converted
                        # Rule: post first; accounting is a view.  The callee
                        # formal's row is revised with the physical dtype the
                        # conversion settled, DERIVED from the actual's cell
                        # and the converted value's cell.
                        #
                        # Program: ``IdentityPage._reaches_origin`` calling
                        # the accepted ``LiveScopeProjection.reaches``.  Wrong
                        # record: an ACCEPTED callee's formal (``restricts``)
                        # had no row in the ambient book, so only its
                        # accounting was written -- the dependency product
                        # then carried ``physical_dtype`` with no row and
                        # every unit composing it refused it.  Rule: an
                        # accepted callee is an immutable source; its
                        # formal's ABI is its own, the caller's conversion
                        # targets it and writes nothing on the callee.
                        from .ssa_record_return_state import (
                            accepted_ssa_component as _accepted_callee,
                        )
                        if not _accepted_callee(callee):
                            revise_ssa_value(
                                callee, int(formal.id), dtype=formal.dtype,
                                shape=formal.shape,
                                stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                                sources=(
                                    ssa_value_identity_cell(caller, actual.id),
                                    ssa_value_identity_cell(caller, converted.id),
                                ),
                                physical={'physical_dtype': target_dtype},
                            )
                            from .frame_identity_book import (
                                _frame_accounting_from_posted,
                                _frame_physical_fields,
                            )
                            formal.accounting = _frame_accounting_from_posted(
                                {**dict(formal.accounting or {}),
                                 'source_physical_dtype': source_dtype},
                                _frame_physical_fields(callee, int(formal.id)),
                            )
                        conversion = {
                            'caller': str(caller.name),
                            'actual_id': int(actual.id),
                            'callee': str(callee.name),
                            'formal_id': int(formal.id),
                            'converted_id': int(converted.id),
                            'source_dtype': str(source_dtype),
                            'target_dtype': str(target_dtype),
                            'kind': (
                                'read_only_scalar_numeric'
                                if logical_scalar_conversion or logical_pointer_scalar_conversion
                                else 'physical_region'
                            ),
                        }
                        caller.metadata['call_input_conversions'] = (
                            *tuple(caller.metadata.get('call_input_conversions', ())),
                            conversion,
                        )
                        page = current_identity_book().page('call_input_conversion')
                        row = (
                            str(caller.name), int(actual.id),
                            str(callee.name), int(formal.id),
                        )
                        conversion_fact = (
                            int(converted.id), str(source_dtype),
                            str(target_dtype), conversion['kind'],
                        )
                        if instruction.attributes.get('source_linked') and instruction.attributes.get('plan_callsite_id') is not None:
                            conversion_fact += (int(instruction.attributes['plan_callsite_id']), str(block_name))
                        conversion_cell = current_identity_book().post(CALL_INPUT_CONVERSION, row, conversion_fact,
                            stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                            provenance=Derived((*identity_cells(caller, actual, converted,
                                _frame_value_cell(callee, formal.id)),
                                *formal_physical_cells)),
                            mode=Mode.REVISE)
                        _publish_converted_frame_binding(call_records, caller, callee, instruction,
                                                         formal, actual, converted, conversion_cell)
                        count += 1
                publication = None
                output_position = instruction.attributes.get('ssa_output_argument')
                if (instruction.op in {'Call', 'call'} and callee is not None
                        and output_position is not None and instruction.res is not None
                        and 0 <= int(output_position) < min(len(instruction.args), len(callee.args))):
                    position = int(output_position)
                    original = instruction.args[position]
                    formal = callee.args[position]
                    target_dtype = (original.accounting or {}).get('physical_dtype') or original.dtype
                    backend_dtype = (formal.accounting or {}).get('physical_dtype') or formal.dtype
                    target_numeric_dtype = _numeric_physical_name(target_dtype)
                    backend_numeric_dtype = _numeric_physical_name(backend_dtype)
                    # Meowdoku conflict.to_dtype('float') is float32 by the
                    # declared dtype layout. Its selected C output formal is
                    # float64, so the existing output Cast must bridge them.
                    if (target_numeric_dtype is not None and backend_numeric_dtype is not None
                            and target_numeric_dtype != backend_numeric_dtype
                            and int(instruction.res.id) == int(original.id)
                            and not (not original.shape and (original.accounting or {}).get('program_abi_storage') == 'span')
                            and int(original.id) not in {int(value.id) for value in caller.args}):
                        # Rule: post first; accounting is a view.  Minted with
                        # its physical record, DERIVED from the original's cell
                        # and the callee formal's cell.
                        temporary_id = mint_ssa_value(caller, CONTROL_CAST,
                            (original, _frame_value_cell(callee, formal.id)),
                            dtype=backend_dtype, shape=original.shape,
                            stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                            physical={'physical_dtype': backend_dtype,
                                'device': original.device})
                        temporary = SSAValue(temporary_id, dtype=backend_dtype, shape=original.shape, device=original.device,
                            accounting={'physical_dtype': posted_ssa_value_fact(
                                    caller, temporary_id).physical_dtype,
                                'call_output_conversion': (callee.name, int(formal.id), caller.name, int(original.id))})
                        instruction.args[position] = temporary
                        instruction.res = temporary
                        if 'output_ids' in instruction.attributes:
                            instruction.attributes['output_ids'] = tuple(
                                temporary.id if int(value_id) == int(original.id) else value_id
                                for value_id in instruction.attributes['output_ids'])
                        publication = Instr('Cast', [temporary], original,
                            attributes={'target_dtype': target_dtype, 'source_dtype': backend_dtype,
                                'physical_call_output_conversion': True})
                        count += 1
                rewritten.append(instruction)
                if publication is not None:
                    rewritten.append(publication)
            block.instrs = rewritten
    report(
        f'physical-call adaptation round {round_index} complete: '
        f'changes={count} call_operands={diagnostics["call_operands"]} '
        f'read_only_queries={diagnostics["queries"]} '
        f'instruction_scans={diagnostics["instruction_scans"]} '
        f'cycle_edges={diagnostics["cycle_edges"]} '
        f'max_depth={diagnostics["max_depth"]} '
        f'elapsed={time.monotonic() - started:.1f}s'
    )
    return count


def _adaptation_state_signature(functions):
    """Return semantic call-boundary state, independent of temporary IDs.

    Conversion passes mint fresh SSA IDs. A syntactic snapshot would regard
    ``cast(cast(x))`` as novel forever even when it repeats the same semantic
    boundary contract. Collapse every compiler conversion result back to its
    source storage identity and compare only formals plus ordered call edges.
    """

    conversion_sources = {}
    for function in functions.values():
        for block in function.blocks.values():
            for instruction in block.instrs:
                if (
                    instruction.res is None
                    or not instruction.args
                    or instruction.op not in {'Cast', 'cast'}
                ):
                    continue
                if any(instruction.attributes.get(key) for key in (
                    'concordant_kernel_input_conversion',
                    'concordant_call_input_conversion',
                    'physical_region_input_conversion',
                    'physical_call_output_conversion',
                )):
                    conversion_sources[int(instruction.res.id)] = int(
                        instruction.args[0].id
                    )

    def storage_identity(value_id):
        current = int(value_id)
        visited = set()
        while current in conversion_sources and current not in visited:
            visited.add(current)
            current = int(conversion_sources[current])
        return current

    def descriptor(value):
        accounting = dict(value.accounting or {})
        return (
            storage_identity(value.id), str(value.dtype),
            tuple(value.shape or ()),
            accounting.get('physical_dtype'),
            accounting.get('exact_region_feed_dtype'),
            accounting.get('program_abi_storage'),
        )

    return tuple(
        (
            str(function_name),
            tuple(descriptor(value) for value in function.args),
            tuple(
                (
                    str(block_name),
                    None if instruction.res is None
                    else descriptor(instruction.res),
                    tuple(descriptor(value) for value in instruction.args),
                    str(instruction.attributes.get('callee', '')),
                    instruction.attributes.get('ssa_output_argument'),
                )
                for block_name, block in function.blocks.items()
                for instruction in block.instrs
                if instruction.op in {'Call', 'call'}
            ),
        )
        for function_name, function in sorted(functions.items())
    )


def adapt_physical_call_inputs(
    functions, *, progress=None,
    defer_unsettled_region_call_results=False,
    call_records=None,
) -> int:
    """Converge physical call-edge contracts and record every adaptation.

    A later caller can settle a region formal after that region's own calls
    were visited in the same ordered scan.  One pass therefore is not a
    whole-program result: the newly settled storage identity must flow back
    through the region on a subsequent round.  Converge monotonically, with a
    structural bound, and publish the round ledger on the shared concordance.
    """
    call_operand_count = sum(
        len(instruction.args)
        for function in functions.values()
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op in {'Call', 'call'}
    )
    # A full scan advances every already-settled call edge. In the adverse
    # function order an acyclic dependency needs at most one round per
    # function. Cycles are rejected by semantic-state recurrence below.
    round_bound = max(1, len(functions) + 1)
    from .concordance_declarations import (
        EXACT_FORMAL_DTYPE, EXACT_REGION_FEED_DTYPE,
        PHYSICAL_CALL_INPUT_ADAPTATION_ROUND,
    )
    from .identity_concordance import ConcordanceRefusal, Derived, Mode
    from .ssa_record_return_state import accepted_ssa_component, ssa_block_identity_cell
    calls = [(caller, block, instruction)
             for caller in functions.values() for block in caller.blocks.values()
             for instruction in block.instrs if instruction.op in {'Call', 'call'}
             and not accepted_ssa_component(caller)]
    if not calls:
        return 0
    book = current_identity_book()
    round_scope = book.mint_scope(
        ('physical-call-input-adaptation', tuple(sorted(map(str, functions)))),
        PHYSICAL_CALL_INPUT_ADAPTATION,
    )
    total = 0

    def round_sources(previous_edges=()):
        sources = []
        for caller, block, instruction in calls:
            sources.append(ssa_block_identity_cell(caller, block.name, book=book))
            callee = functions.get(str(instruction.attributes.get('callee', '')))
            for owner, values in ((caller, instruction.args),
                                  (callee, () if callee is None else callee.args)):
                if owner is None:
                    continue
                for value in values:
                    sources.append(_frame_value_cell(owner, int(value.id)))
                    for declaration in (EXACT_REGION_FEED_DTYPE, EXACT_FORMAL_DTYPE):
                        sources.append(book.latest_ref(declaration, (str(owner.name), int(value.id))))
            if callee is not None:
                for value, formal in zip(instruction.args, callee.args):
                    sources.append(book.latest_ref(CALL_INPUT_CONVERSION,
                        (str(caller.name), int(value.id), str(callee.name), int(formal.id))))
        sources.extend(book.latest_ref(CALL_INPUT_CONVERSION, edge) for edge in previous_edges)
        return tuple(dict.fromkeys(cell for cell in sources if cell is not None))
    report = progress or (lambda _message: None)
    report(
        'physical-call adaptation fixed point start: '
        f'functions={len(functions)} call_operands={call_operand_count} '
        f'round_bound={round_bound}'
    )
    state = _adaptation_state_signature(functions)
    seen_states = {state: -1}
    for round_index in range(round_bound):
        # The helper may borrow caller-owned descriptor spans. Publish the
        # actual call positions before demanding its formal physical layout.
        from .identity_concordance import publish_formal_actual_occurrences
        round_occurrences = publish_formal_actual_occurrences(
            functions, book=book, call_table=call_records)
        sources = round_sources()
        if not sources:
            raise ConcordanceRefusal("physical call-input adaptation has no recorded call inputs")
        previous_edges = tuple(
            (str(caller.name), int(value.id), str(callee.name), int(formal.id))
            for caller, _block, instruction in calls
            if (callee := functions.get(str(instruction.attributes.get('callee', '')))) is not None
            for value, formal in zip(instruction.args, callee.args)
        )
        changed = _adapt_physical_call_inputs_round(
            functions, progress=progress, round_index=round_index,
            defer_unsettled_region_call_results=(
                defer_unsettled_region_call_results
            ),
            call_records=call_records,
        )
        book.post(PHYSICAL_CALL_INPUT_ADAPTATION_ROUND, (round_scope, round_index),
                  int(changed), stage=PHYSICAL_CALL_INPUT_ADAPTATION,
                  provenance=Derived(tuple(dict.fromkeys((*sources, *round_sources(previous_edges))))),
                  mode=Mode.CONCORD)
        # Program: loop corpus c124/c209.  This round's census named calls
        # by block index; this round's Casts, and later dead-work reduction
        # and pruning, move those calls.  Rows left live named a Cast or Ret
        # as the call, and late frame-formal classification indexed an absent
        # operand.  The view closes with the round; later censuses restate.
        from .source_formal_occurrence_pruning import close_round_occurrences
        close_round_occurrences(
            book, round_occurrences,
            book.latest_ref(PHYSICAL_CALL_INPUT_ADAPTATION_ROUND, (round_scope, round_index)))
        total += changed
        if changed == 0:
            report(
                'physical-call adaptation fixed point converged: '
                f'rounds={round_index + 1} total_changes={total}'
            )
            return total
        next_state = _adaptation_state_signature(functions)
        previous_round = seen_states.get(next_state)
        if previous_round is not None:
            raise ValueError(
                'physical call input adaptation repeated a completed state: '
                f'round {round_index} returned to round {previous_round}; '
                f'last round reported {changed} change(s) over '
                f'{call_operand_count} call operands'
            )
        seen_states[next_state] = round_index
        state = next_state
    raise ValueError(
        'physical call input adaptation did not converge after '
        f'{round_bound} rounds over {call_operand_count} call operands'
    )
