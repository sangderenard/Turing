"""Which stage last touches each declared identity-book page: when it goes cold.

``PAGE_LIFECYCLE`` classifies every page ``concordance_declarations`` (and
``identity_concordance``) declares by

* ``written_in`` -- the LATEST compile stage whose code posts to the page,
* ``read_in``    -- the latest stage whose code reads it,
* ``cold_after`` -- the stage after which no code touches the page again; once
  that stage has completed the page may be spilled (``identity_spill``).  A
  write reloads a spilled page exactly as a read does, so ``cold_after`` is the
  later of the two.  ``None``: never spilled (the policy and receipt pages, the
  scope bookkeeping every post consults, and the book's private edge pages,
  whose rows follow the page that owns them).

The stages are the progress layer's (``shell_telemetry.COMPILE_STAGES``) with
one declared refinement: ``"ssa-lowering:functions"``, the per-function lowering
loop that ends at the ``"ssa-program: dispatch region copies released"``
boundary and is the only stage with its own boundary inside ``ssa-lowering``.

HOW IT WAS READ.  By static reference, not by trace.  Every code reference
(a ``Name``/``Attribute`` of the page's constant, alias-aware, or the page's
name as a string constant; comments and docstrings do not count) was mapped to
the function that makes it, and each function to the stage it runs in: whole
modules for the single-stage ones (``graph_express2``: ingestion;
``precompile_to_ssa``, ``hierarchical_plan``, ``loop_composer``: the
per-function lowering loop; the emission and backend modules), function by
function for the multi-stage ones (``fortran_c_shell``,
``identity_concordance``: the late repairs and the compile-tail detector are
``pre-native-repairs``; everything under ``_class_surface_ssa_program`` is
``ssa-lowering``).  The reducer, the planner posts and the callsite
specialization run in several stages and are assigned their LATEST.  A wrong
stage can therefore only make a page spill later than it could (a spilled page
is read back when touched, so a too-early assignment costs a reload, never a
wrong answer).

Readers that walk the whole book do not pin a page: the compile-tail unsourced
detector and the log read every page through ``IdentityBook.borrowed``.  The
book's own ``post`` / ``edges_into`` / ``edges_out_of`` / ``mint_of`` touch the
private edge pages, which follow their owners.

Completed stages by boundary (``BOUNDARY_COMPLETES``):

* ``"ssa-source: topology reduced, program ABI reattached"``: through topology-reduction
* ``"ssa-source: call topology validated"``: through call-topology
* ``"ssa-source: control/operator graph planned"``: through graph-planning
* ``"ssa-program: dispatch region copies released"``: through ssa-lowering:functions
* ``"ssa-source: repository SSA lowered"``, ``"ssa-source: deployment released"``: through ssa-lowering
* ``"compile: end"``: through pre-native-repairs
* emission and build are not lowering boundaries; ``spill_cold_pages(book,
  "build")`` is what a caller that owns them calls when the build is done.

Pages by ``cold_after`` (this table is generated from ``PAGE_LIFECYCLE``; the
counts are pages, not cells):

* never spilled (10)
* source-closure (8)
* graph-planning (1)
* ssa-lowering:functions (30)
* ssa-lowering (181)
* pre-native-repairs (193)
* emission (52)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .shell_telemetry import COMPILE_STAGES

#: The stages in order: the progress layer's, plus the per-function lowering
#: loop inside ssa-lowering.
SPILL_STAGES: tuple[str, ...] = tuple(
    item
    for stage in COMPILE_STAGES
    for item in (
        ("ssa-lowering:functions", stage.key) if stage.key == "ssa-lowering"
        else (stage.key,)
    )
)
_INDEX = {key: position for position, key in enumerate(SPILL_STAGES)}

#: Stage-boundary label (``memory_regulation.stage_boundary``) -> the last
#: stage that has COMPLETED when it is reached.
BOUNDARY_COMPLETES: dict[str, str] = {
    "ssa-source: topology reduced, program ABI reattached": "topology-reduction",
    "ssa-source: call topology validated": "call-topology",
    "ssa-source: control/operator graph planned": "graph-planning",
    "ssa-program: dispatch region copies released": "ssa-lowering:functions",
    "ssa-source: repository SSA lowered": "ssa-lowering",
    "ssa-source: deployment released": "ssa-lowering",
    "compile: end": "pre-native-repairs",
}


@dataclass(frozen=True)
class PageLifecycle:
    written_in: str | None
    read_in: str | None
    cold_after: str | None


CLOSURE = "source-closure"
PLANNING = "graph-planning"
FUNCTIONS = "ssa-lowering:functions"
LOWERING = "ssa-lowering"
REPAIRS = "pre-native-repairs"
EMISSION = "emission"

PAGE_LIFECYCLE: dict[str, PageLifecycle] = {
    # Live structural recipes are consulted through finalization and by
    # accepted-component readers. Their proof imports retain their owner;
    # they are book edges, not scratch lowering pages: cold only once
    # emission is done (a later touch reloads them).  They are not in
    # ``identity_spill.NEVER_SPILLED``, so ``None`` here was not "never
    # spilled" -- a budget spill could already take them.
    "concordance_imported_cell": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "live_derivation": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "structural_value": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "boundary_transport": PageLifecycle("compiler-finalization", EMISSION, EMISSION),
    "optional_value_structure": PageLifecycle(REPAIRS, EMISSION, EMISSION),
    "aggregate_return_layout": PageLifecycle(REPAIRS, EMISSION, EMISSION),
    "glyph_sequence_step": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "graph_math_output": PageLifecycle(LOWERING, EMISSION, EMISSION),
    "abstract_tensor_program_value": PageLifecycle(LOWERING, None, LOWERING),
    "aggregate_ledger": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "aggregate_passthrough_rebinding": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "alias_application_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "annotation_declaration": PageLifecycle(CLOSURE, None, CLOSURE),
    "argument_binding": PageLifecycle(None, REPAIRS, REPAIRS),
    "argument_binding_resolution": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "backward_rule_definition": PageLifecycle(None, LOWERING, LOWERING),
    "bounded_fixed_point_round": PageLifecycle(LOWERING, None, LOWERING),
    "call_argument_operand": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "call_binding": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "call_binding_input": PageLifecycle(None, LOWERING, LOWERING),
    "call_edge": PageLifecycle(None, LOWERING, LOWERING),
    "call_input_conversion": PageLifecycle(None, LOWERING, LOWERING),
    "call_input_storage_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "call_link_order_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "call_record": PageLifecycle(None, LOWERING, LOWERING),
    "call_record_pair_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "callable_identity_concordance": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "callsite_argument": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "callsite_argument_role": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "callsite_descriptor_reuse": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "returned_aggregate_call": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "callsite_return_member": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "callsite_return_specialization": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "callsite_tensor_result_specialization": PageLifecycle(LOWERING, None, LOWERING),
    "canonical_value": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "carried_port_value": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "carried_snapshot": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "cell_set": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "class_declaration": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "class_field_declaration": PageLifecycle(CLOSURE, LOWERING, LOWERING),
    "class_subtype": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_record_view_schema": PageLifecycle(CLOSURE, LOWERING, LOWERING),
    "class_method_declaration": PageLifecycle(CLOSURE, None, CLOSURE),
    "compile_policy": PageLifecycle(LOWERING, LOWERING, None),
    "concordance_dependents": PageLifecycle(None, None, None),
    "concordance_edge": PageLifecycle(None, REPAIRS, None),
    "concordance_mint": PageLifecycle(None, REPAIRS, None),
    "concordance_unsourced": PageLifecycle(None, REPAIRS, None),
    "constant_role": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "consumer_operand": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "contract_demand": PageLifecycle(CLOSURE, LOWERING, LOWERING),
    "control_block": PageLifecycle(PLANNING, FUNCTIONS, FUNCTIONS),
    "control_block_placement": PageLifecycle(PLANNING, FUNCTIONS, FUNCTIONS),
    "control_program": PageLifecycle(PLANNING, EMISSION, EMISSION),
    "control_uniform_dtype": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "control_value_alias": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "control_value_binding": PageLifecycle(FUNCTIONS, EMISSION, EMISSION),
    "control_value_concordance": PageLifecycle(FUNCTIONS, LOWERING, LOWERING),
    "copy_value_shape": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "cross_function_references": PageLifecycle(LOWERING, None, LOWERING),
    "dead_structural_retirement": PageLifecycle(REPAIRS, None, REPAIRS),
    "pure_call_retirement": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "passthrough_output_retirement": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "declared_parameter": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "deployment_region": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_atomic_site_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "deployment_region_member": PageLifecycle(LOWERING, None, LOWERING),
    "dispatch_store": PageLifecycle(LOWERING, None, LOWERING),
    "emission_artifact": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "emission_function": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "emission_unit": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "entry_record_handle_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "exact_formal_dtype": PageLifecycle(None, None, REPAIRS),
    "exact_region_feed_dtype": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "executable_node": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "external_call_lowering": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "external_callsite": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "external_derivative": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "external_function": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "external_function_name": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "external_leaf": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "external_leaf_value": PageLifecycle(LOWERING, None, LOWERING),
    "field_slot_storage_concordance": PageLifecycle(None, FUNCTIONS, FUNCTIONS),
    "formal_actual_concordance": PageLifecycle(None, None, REPAIRS),
    "formal_actual_occurrence_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "formal_literal": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "formal_shape": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "formal_storage_resolution": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "program_abi_frame_transition": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "frame_lease_link": PageLifecycle(None, LOWERING, LOWERING),
    "function_address": PageLifecycle(CLOSURE, LOWERING, LOWERING),
    "function_output": PageLifecycle(FUNCTIONS, EMISSION, EMISSION),
    "function_parameter": PageLifecycle(FUNCTIONS, EMISSION, EMISSION),
    # Authored ProcessGraph linking posts sockets during ingestion and again
    # after topology reduction, before planning. No later pass reads the page.
    "graph_function_socket": PageLifecycle(PLANNING, None, PLANNING),
    "graph_work_publication": PageLifecycle(PLANNING, REPAIRS, REPAIRS),
    "hierarchy_global_value": PageLifecycle(FUNCTIONS, None, FUNCTIONS),
    "hierarchy_value": PageLifecycle(FUNCTIONS, None, FUNCTIONS),
    "identity_transition": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "indexed_store_site": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "ingestion_value": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "kernel_by_value_formal_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "kernel_input_conversion": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "layout_state": PageLifecycle(None, REPAIRS, REPAIRS),
    "layout_supersession": PageLifecycle(None, LOWERING, LOWERING),
    "lexical_read_binding": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "operand_position_orphan": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "linked_caller_member": PageLifecycle(None, LOWERING, LOWERING),
    "loop_carried_binding": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "loop_carried_entry": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "loop_continuation_rewire_concordance": PageLifecycle(None, FUNCTIONS, FUNCTIONS),
    "loop_entry_state": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "loop_record_layout_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "loop_record_schema_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "loop_region_membership": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "plan_region_value_dtype": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "loop_result_port_binding": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "loop_result_reconciliation": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "loop_result_use_rebinding": PageLifecycle(FUNCTIONS, None, FUNCTIONS),
    "loop_scope": PageLifecycle(None, REPAIRS, REPAIRS),
    "loop_scope_inner_transition": PageLifecycle(None, REPAIRS, REPAIRS),
    "member_formals": PageLifecycle(None, REPAIRS, REPAIRS),
    "memory_release_receipt": PageLifecycle(None, None, None),
    "name_binding": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "name_binding_capture": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "name_binding_loop_owner": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_closure_environment": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_closure_capture": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_closure_callable": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_thread_region": PageLifecycle("topology-reduction", REPAIRS, REPAIRS),
    "source_thread_region_member": PageLifecycle("topology-reduction", REPAIRS, REPAIRS),
    "source_thread_region_edge": PageLifecycle("topology-reduction", REPAIRS, REPAIRS),
    "source_thread_region_schedule": PageLifecycle(PLANNING, REPAIRS, REPAIRS),
    "source_thread_region_gap": PageLifecycle("topology-reduction", REPAIRS, REPAIRS),
    "source_sync_operator": PageLifecycle("topology-reduction", REPAIRS, REPAIRS),
    "lowered_source_function": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "ssa_process_call": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_formal_order": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_thread_argument_pack": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_control_ir": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_control_operator": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_cut": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_scope": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_node": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_edge": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_child": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_call": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_binding": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_policy": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_schedule": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_operator_kind": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "process_graph_operands": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "synchronization_literal": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_synchronization": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_process_operation": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_thread_body": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_thread_activation": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_thread_capture_use": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_thread_argument": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "native_exception_control_gap": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "ssa_control_edge": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "ssa_arm_continuation": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_loop_control_site": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_loop_site_edge": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_loop_site_view": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_loop_exit_read": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_activity_arm_relation": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_loop_control_work": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_resource_conversion": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_resource_scope": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_resource_control": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_exception_ingestion": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_gradient_tracking_mark": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_identity_wash": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_exception_node": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_exception_operation": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_exception_guard": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_failure_site": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "c_exception_operation": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "llvm_exception_operation": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "c_operator_safety": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "c_failure_exit": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "thread_capture_contract": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "thread_capture_columns": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "ssa_thread_body": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "ssa_thread_activation": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "ssa_thread_context": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "ssa_synchronization": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "c_synchronization_policy": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "ssa_synchronization_procedure": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "c_thread_activation": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "c_thread_extents": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "lock_box_entry": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_mutex_binding": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_control_rendezvous": PageLifecycle("topology-reduction", REPAIRS, REPAIRS),
    "native_loop_value": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "numeral_leaf_materialization_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "numeral_record_literal_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "numeral_return_leaves_concordance": PageLifecycle(None, LOWERING, LOWERING),
    # Written under ``_class_surface_ssa_program`` (record ABI
    # materialization / frame binding; the access survey); read by nothing
    # after.
    "numeral_leaf_width_concordance": PageLifecycle(LOWERING, None, LOWERING),
    "record_field_demand_concordance": PageLifecycle(LOWERING, None, LOWERING),
    "operator_result_type_concordance": PageLifecycle(FUNCTIONS, REPAIRS, REPAIRS),
    "output_identity_concordance": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "page_spill_receipt": PageLifecycle(None, None, None),
    "parameter_abi_kind": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "root_call_record": PageLifecycle(CLOSURE, LOWERING, LOWERING),
    "called_inventory": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "call_edge_actual": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "called_generic_claim": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "parameter_annotation": PageLifecycle(CLOSURE, LOWERING, LOWERING),
    "parameter_record_class": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "host_callback_admission": PageLifecycle(CLOSURE, FUNCTIONS, FUNCTIONS),
    "phi_edge_projection_placement_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "phi_initial_binding": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "physical_call_input_adaptation_fixed_point": PageLifecycle(None, LOWERING, LOWERING),
    "planner_specialization": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "planner_receiver_field_specialization": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_field_transfer_object_step": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "planner_tensor_descriptor": PageLifecycle(None, None, REPAIRS),
    "planning_alias_transition_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "planning_value_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "precision_channel_shape_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "precision_declared_formal_width_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "program_abi_field_slot": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "program_abi_keyed_row_record": PageLifecycle(None, LOWERING, LOWERING),
    "propagated_frame_tail_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "proven_literal": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "proven_shape": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "pruned_callee_formal_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "receiver_field_slot_read": PageLifecycle(FUNCTIONS, LOWERING, LOWERING),
    "receiver_nested_record_field_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "record_descriptor": PageLifecycle(None, REPAIRS, REPAIRS),
    "record_descriptor_merge": PageLifecycle(None, LOWERING, LOWERING),
    "record_field_access": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_field_access_path": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_field_decomposition": PageLifecycle(None, LOWERING, LOWERING),
    "record_field_incoming_slot": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_field_layout_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_field_resident_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "record_field_sequence_view": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_field_storage_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "record_forwarding_edge": PageLifecycle(None, LOWERING, LOWERING),
    "record_forwarding_unresolved_actual": PageLifecycle(None, LOWERING, LOWERING),
    "record_member": PageLifecycle(None, REPAIRS, REPAIRS),
    "record_parameter_row_handle": PageLifecycle(None, LOWERING, LOWERING),
    "record_parameter_value": PageLifecycle(None, LOWERING, LOWERING),
    "record_phi_expansion": PageLifecycle(LOWERING, None, LOWERING),
    "record_phi_temporal_fallback_concordance": PageLifecycle(LOWERING, None, LOWERING),
    "record_return_field_selection": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_return_layout": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_return_phi_input_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "record_scalar_shape_concordance": PageLifecycle(LOWERING, None, REPAIRS),
    "record_storage_alias": PageLifecycle(None, LOWERING, LOWERING),
    "reducer_field_state": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "region_capture_binding": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "region_feed_consumer": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "region_signature": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "region_value_dtype": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "repository_kernel_definition": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "repository_kernel_value": PageLifecycle(LOWERING, None, LOWERING),
    "result_storage_binding": PageLifecycle(None, LOWERING, LOWERING),
    "return_site_container": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "return_site_field_state": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "return_site_slot": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "row_leaf_view": PageLifecycle(None, LOWERING, LOWERING),
    "scalar_integer_width": PageLifecycle(EMISSION, None, EMISSION),
    "scalar_item_merge": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "scalar_kernel_operand_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "scalar_parameter": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "scheduled_call_argument": PageLifecycle(None, LOWERING, LOWERING),
    "schema_node": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "scope_origin": PageLifecycle(LOWERING, LOWERING, None),
    "scope_registry": PageLifecycle(LOWERING, LOWERING, None),
    "sequence_column_claims": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "sequence_contract_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "sequence_descriptor": PageLifecycle(None, REPAIRS, REPAIRS),
    "sequence_member": PageLifecycle(None, REPAIRS, REPAIRS),
    "sequence_residency": PageLifecycle(None, None, REPAIRS),
    "sequence_row_dtype_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "sequence_row_layout_concordance": PageLifecycle(None, LOWERING, LOWERING),
    "shape.linked": PageLifecycle(None, LOWERING, LOWERING),
    "shape.node": PageLifecycle(None, LOWERING, LOWERING),
    "shape_scope_function": PageLifecycle(LOWERING, LOWERING, None),
    "shape_transformation_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "shape_transformation_dependents": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "shape_transformation_state": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "single_input_phi_descriptor_concordance": PageLifecycle(None, REPAIRS, REPAIRS),
    "source_aggregate_layout": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_call_result_identity_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_callsite_activation_concordance": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_control_specialization_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_enum_glyph_table": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_field_identity_concordance": PageLifecycle(CLOSURE, REPAIRS, REPAIRS),
    "source_function_reachability_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_glyph_sequence": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_literal_value": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_method_identity_concordance": PageLifecycle(CLOSURE, CLOSURE, CLOSURE),
    "native_object_source": PageLifecycle(LOWERING, EMISSION, EMISSION),
    "source_numeric_specialization_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_optional_glyph_carry": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_page_fact_class": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_definition_concordance": PageLifecycle(CLOSURE, CLOSURE, CLOSURE),
    "source_pursuit_activation_concordance": PageLifecycle(CLOSURE, CLOSURE, CLOSURE),
    "source_python_identity_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_record_class_concordance": PageLifecycle(CLOSURE, LOWERING, LOWERING),
    "source_sequence_mutation_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_sort_contract": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_span": PageLifecycle(CLOSURE, REPAIRS, REPAIRS),
    "source_value_class_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    # The reducer's numeric source facts (written in topology reduction and
    # callsite specialization, read by the deployment strategy, the tensor
    # SSA lowering and the precision expansion): the value-class page's rule.
    "source_numeric_component_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_numeric_intrinsic_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_numeric_operator_specialization_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    # Written at the compile's entry from the authored annotations, read by
    # the compile-tail detector: the source span page's rule.
    "source_numeric_type_dependency_concordance": PageLifecycle(CLOSURE, REPAIRS, REPAIRS),
    # Written at the compile's entry, read by nothing after: the annotation
    # declaration page's rule.
    "source_numeric_method_dependency_concordance": PageLifecycle(CLOSURE, None, CLOSURE),
    "source_numeric_parameter_abi_concordance": PageLifecycle(CLOSURE, None, CLOSURE),
    # Written at the compile's entry from the annotations and again from the
    # formals' propagated descriptors after reduction; read by the record
    # return / linked literal lowering under ``_class_surface_ssa_program``.
    "source_numeric_record_abi_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    # Written from the formals' propagated descriptors after reduction; read
    # by nothing after.
    "source_numeric_parameter_record_view_concordance": PageLifecycle(LOWERING, None, LOWERING),
    # Published as the normalized source enters ``_class_surface_ssa_program``;
    # read by nothing after.
    "assignment_projection_source_concordance": PageLifecycle(LOWERING, None, LOWERING),
    "source_operator_dispatch_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_parameter_identity_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_precision_boundary_concordance": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "source_precision_operator_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_precision_pack_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_precision_region_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_receiver_constructor_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "source_type_normalization_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "ssa_block": PageLifecycle(FUNCTIONS, LOWERING, LOWERING),
    "ssa_block_geometry": PageLifecycle(FUNCTIONS, REPAIRS, REPAIRS),
    "ssa_constant_materialization": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "ssa_constant_hoist": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "ssa_call_shape": PageLifecycle(LOWERING, None, LOWERING),
    "ssa_call_shape_evidence": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "ssa_field_version": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "ssa_shape_materialization": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "ssa_value": PageLifecycle(LOWERING, EMISSION, EMISSION),
    "state_machine_declaration": PageLifecycle(CLOSURE, None, CLOSURE),
    "static_attribute_state": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "static_reference_use": PageLifecycle(LOWERING, None, LOWERING),
    "static_symbol_definition": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "storage_root": PageLifecycle(FUNCTIONS, FUNCTIONS, FUNCTIONS),
    "string_glyph_vocabulary": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "string_table_entry": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "struct_descriptor": PageLifecycle(None, REPAIRS, REPAIRS),
    "struct_member": PageLifecycle(None, REPAIRS, REPAIRS),
    "structural_specialization_fixed_point": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "symbolic_cache_build": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "symbolic_cache_staleness": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "symbolic_equation": PageLifecycle(LOWERING, None, LOWERING),
    "symbolic_equation_output": PageLifecycle(LOWERING, None, LOWERING),
    "symbolic_ingested_expression": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "symbolic_subexpression": PageLifecycle(LOWERING, None, LOWERING),
    "symbolic_transform": PageLifecycle(LOWERING, None, LOWERING),
    "table_owner": PageLifecycle(None, None, REPAIRS),
    "tensor_operation_parameter": PageLifecycle(LOWERING, None, LOWERING),
    "tensor_metadata_call_binding": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "tensor_reduction_domain_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "tensor_shape_concordance": PageLifecycle(FUNCTIONS, LOWERING, LOWERING),
    "tensor_shape_settlement_concordance": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "tensor_shape_enrichment": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "call_result_projection_concordance": PageLifecycle(PLANNING, REPAIRS, REPAIRS),
    "transformation_decision": PageLifecycle(None, LOWERING, LOWERING),
    "transformation_event": PageLifecycle(None, LOWERING, LOWERING),
    "transformation_rejection": PageLifecycle(None, LOWERING, LOWERING),
    "union_descriptor": PageLifecycle(None, REPAIRS, REPAIRS),
    "union_member": PageLifecycle(None, REPAIRS, REPAIRS),
    "union_alternative_state": PageLifecycle(LOWERING, REPAIRS, REPAIRS),
    "value_shape": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "value_shape_polymorphism": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "value_union_descriptor": PageLifecycle(None, REPAIRS, REPAIRS),
    "value_union_member": PageLifecycle(None, REPAIRS, REPAIRS),
    "value_type_abi": PageLifecycle(LOWERING, LOWERING, LOWERING),
    "value_type_tag": PageLifecycle(FUNCTIONS, LOWERING, LOWERING),
    "while_carried_test": PageLifecycle(FUNCTIONS, None, FUNCTIONS),
    # Pages declared after this table was last read (issue 1a6f0c9e).  Each
    # is classified CONSERVATIVELY by static reference: the module of every
    # reference was found, and the page is assigned the latest stage any of
    # them may run in -- emission when an emission or backend module
    # (ssa_c_backend, c_shell_sections, deployment_outlining, the storage
    # requirements, the aggregate / record-return ABI, the native tensor
    # family, the scalar batch, the compilation product) touches it, and
    # pre-native-repairs otherwise (most are read by the compile-tail
    # detector in identity_concordance).  written_in / read_in are that same
    # upper bound, not a per-reference split.  Too late only keeps a page
    # resident longer; refine a page to an earlier stage when its references
    # are traced.
    "assignment_projection_identity_concordance": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "borrowed_record_span_role": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "builtin_iterable_element": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "c_deployment_policy": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "c_shell_section": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "c_shell_section_build": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "c_shell_section_demand": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "call_edge_int_range": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "callsite_projection_identity_concordance": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "declared_tensor_operation": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "function_return_annotation": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "glsl_pure_function_source": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "graph_tensor_descriptor": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "guarded_call_actual_range": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "item_operand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "law_value_axes": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "loop_native_scalar_union_gap": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "loop_storage_version": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "loop_update_minimum_trips": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "method_return_annotation": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "native_tensor_family_source": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "native_tensor_result_family": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "native_tensor_wrap": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "numerical_constructor_code_reference": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "numerical_constructor_default": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "numerical_constructor_dimension": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "numerical_dtype_operand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "numerical_schema_operand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "process_escape_classification": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "public_owned_sequence_return": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "public_source_entry": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "record_owned_return_projection": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "return_output_arms": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "runtime_arange_parameters": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "scalar_batch_contract": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "semantic_output": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "sequence_column_type_abi": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "sequence_helper_heap_operation": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "sequence_storage_lifetime": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "shape.ssa": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_activity_corridor": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_actual_formal": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_closed_class_alternatives": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_closed_tuple_lengths": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_field_effect_completion": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_field_state_transfer": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_object_alias": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_parameter_default": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_call_tuple_member_projection_demand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_callable_signature": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_class_union_native_gap": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_closed_aggregate_lengths": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_closed_class_alternatives": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_closure_free_names": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_comprehension_capacity_bound": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "source_constructor_field_effect_demand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_dispatch_target": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_evidence_flush_round": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_exception_normal_binding": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_extraction_identity": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_field_sequence_element": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_formal_closed_class_alternatives": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_formal_closed_tuple_lengths": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_function_exit_field_state": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_guarded_mapping_payload": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_int_range_concordance": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_intrinsic_admission": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_lambda_normalization": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_mapping_get_copy_state_demand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_mapping_get_key_version_demand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_mapping_get_read": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_method_receiver_class_demand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_named_tuple_layout": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_owned_sequence_return": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "local_bytearray_return": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "forwarded_local_bytes_return": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "source_parameter_default": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_parameter_memory_contract": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_private_dynamic_sequence": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_resource_admission_demand": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_sequence_capacity_bound": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "source_sequence_constructor_snapshot": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_tensor_prefix_slice": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_tensor_shape_dimension": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_terminal_return": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_thread_barrier_policy": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_thread_region_control": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_tuple_key_native_gap": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "source_value_record_view": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "ssa_deployment_discovery": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "ssa_deployment_outline": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "static_shape_parameter": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "tensor_elementwise_extent_binding": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_declared_input_extent": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_heap_consumer_nonescape": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "tensor_heap_owner_call_binding": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "tensor_heap_release_binding": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "tensor_metadata_result_binding": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_output_capacity_bound": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_owned_heap_binding": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_runtime_broadcast_validity": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_runtime_broadcast_extension": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_runtime_prefix_slice_geometry": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_runtime_reshape_validity": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_runtime_scan_geometry": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "tensor_runtime_topk_selection": PageLifecycle(REPAIRS, REPAIRS, REPAIRS),
    "tensor_runtime_view_geometry": PageLifecycle(EMISSION, EMISSION, EMISSION),
    "tensor_source_owned_return": PageLifecycle(EMISSION, EMISSION, EMISSION),
}


def cold_after(page: str) -> str | None:
    """The stage after which ``page`` is cold, or None (never spilled / not
    classified: an unclassified page is never spilled)."""
    entry = PAGE_LIFECYCLE.get(page)
    return None if entry is None else entry.cold_after


def cold_pages(pages: Iterable[str], completed_through: str) -> list[str]:
    """The pages among ``pages`` whose ``cold_after`` stage is at or before
    ``completed_through`` (a ``SPILL_STAGES`` key): no code touches them again."""
    limit = _INDEX[completed_through]
    found = []
    for name in pages:
        stage = cold_after(name)
        if stage is not None and _INDEX[stage] <= limit:
            found.append(name)
    return found


def spill_cold_pages(
    book: Any, completed_through: str, *, trigger: str = "explicit",
    budget_bytes: int | None = None, boundary: str = "",
) -> Any:
    """Spill every page of ``book`` that is cold once ``completed_through`` has
    completed (see ``identity_spill.spill_pages``)."""
    names = cold_pages(tuple(dict.keys(book.pages)), completed_through)
    return book.spill_pages(
        names, trigger=trigger, budget_bytes=budget_bytes, boundary=boundary,
    )
