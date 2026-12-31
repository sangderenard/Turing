"""Source-conditional membership must use authored syntax, not AST tokens."""

from __future__ import annotations

import ast
import copy
from types import SimpleNamespace

import networkx as nx

from src.compiler.glsl_deployment_strategy import (
    _ordinary_conditional_control_programs,
    _optional_presence_control_expression,
    _repair_missing_phi_initial_identities,
    _record_field_state_keys,
)
from src.compiler.control_source import (
    ConditionalBlock, ControlExpression, ControlProgram, SequenceBlock,
    ControlSequenceMutation, LoopControlBlock, SequenceMutationBlock,
    StatementBlock, WhileBlock,
    enrich_represented_conditionals,
)
from src.compiler.glsl_deployment_strategy import _retain_source_sequence_mutation_records
from src.compiler.fortran_c_shell import (
    _apply_phi_initial_identity_repairs_to_control,
    _install_lexical_sequence_mutations,
)


def _optional_field_graph(*, duplicate_presence=False):
    graph = nx.DiGraph()
    graph.graph['identity_table'] = {'self': (1,), 'limit': (2,)}
    graph.add_node(1, type='Input', value_id=1, parents=[], attributes={
        'binding_name': 'self', 'binding_kind': 'parameter',
    })
    graph.add_node(2, type='GetAttr', value_id=2, parents=[(1, 'value')],
                   attributes={'attribute': 'limit'})
    graph.add_node(3, type='Input', value_id=3, parents=[], attributes={
        'program_abi_optional_presence': True,
        'program_abi_optional_present_when': True,
        'program_abi_parameter': 'self',
        'program_abi_field': 'limit',
    })
    if duplicate_presence:
        graph.add_node(4, type='Input', value_id=4, parents=[], attributes={
            'program_abi_optional_presence': True,
            'program_abi_optional_present_when': True,
            'program_abi_parameter': 'self',
            'program_abi_field': 'limit',
        })
    return graph


def test_erased_optional_none_test_uses_exact_presence_slot():
    graph = _optional_field_graph()
    is_present = ast.parse('limit is not None', mode='eval').body
    is_absent = ast.parse('limit is None', mode='eval').body

    present = _optional_presence_control_expression(graph, is_present)
    absent = _optional_presence_control_expression(graph, is_absent)

    assert (present.op, present.value_id) == ('optional_presence', 3)
    assert present.optional_payload_value_id == 2
    assert absent.op == 'not'
    assert absent.operands[0].op == 'optional_presence'
    assert absent.operands[0].value_id == 3
    assert graph.graph['optional_presence_control_receipts'] == ({
        'name': 'limit',
        'payload_value_id': 2,
        'presence_value_id': 3,
        'parameter': 'self',
        'field': 'limit',
        'comparison': 'is_not_none',
        'predicate': 'presence',
        'priority': 'exact_program_abi_optional_presence',
        'tie_policy': 'incumbent',
    }, {
        'name': 'limit',
        'payload_value_id': 2,
        'presence_value_id': 3,
        'parameter': 'self',
        'field': 'limit',
        'comparison': 'is_none',
        'predicate': 'not_presence',
        'priority': 'exact_program_abi_optional_presence',
        'tie_policy': 'incumbent',
    })


def test_ambiguous_optional_presence_keeps_unresolved_incumbent():
    graph = _optional_field_graph(duplicate_presence=True)
    expression = ast.parse('limit is not None', mode='eval').body

    assert _optional_presence_control_expression(graph, expression) is None
    assert 'optional_presence_control_receipts' not in graph.graph


def test_retained_presence_test_does_not_use_one_arm_of_a_merged_record():
    graph = _optional_field_graph()
    expression = ast.parse('limit is not None', mode='eval').body
    graph.graph['identity_table']['limit'] = (2, 5)
    graph.add_node(5, type='Phi', value_id=5)
    graph.add_node(6, type='Constant', value_id=6, constant=None)
    graph.add_node(7, type='not_equal', value_id=7, expr_obj=expression,
                   parents=[(5, 'lhs'), (6, 'rhs')])

    assert _optional_presence_control_expression(graph, expression, 7) is None
    assert 'optional_presence_control_receipts' not in graph.graph


def test_erased_optional_none_test_recovers_receiver_from_identity_history():
    graph = _optional_field_graph()
    graph.nodes[1]['attributes'].pop('binding_name')
    expression = ast.parse('limit is not None', mode='eval').body

    predicate = _optional_presence_control_expression(graph, expression)

    assert (predicate.op, predicate.value_id) == ('optional_presence', 3)
    assert predicate.optional_payload_value_id == 2
    assert graph.graph['optional_presence_control_receipts'][0][
        'parameter'
    ] == 'self'


def test_missing_phi_initial_uses_unique_nearest_identity_ancestor():
    graph = nx.DiGraph()
    graph.graph['identity_table'] = {'value': (9, 10, 20, 40)}
    graph.add_node(9, value_id=9, type='Input', parents=[])
    graph.add_node(10, value_id=10, type='LoopResult', parents=[(9, 'value')])
    graph.add_node(20, value_id=20, type='maximum', parents=[(10, 'arg:0')])
    graph.add_node(30, value_id=30, type='LoopResult', parents=[(10, 'value')])
    graph.add_node(40, value_id=40, type='Phi', parents=[
        (20, 'body'), (30, 'orelse'),
    ], attributes={
        'binding_name': 'value', 'initial_value_id': 99,
    })

    receipts = _repair_missing_phi_initial_identities(graph)

    assert receipts == ({
        'phi_value_id': 40,
        'binding_name': 'value',
        'missing_initial_value_id': 99,
        'resident_initial_value_id': 10,
        'dataflow_distance': 2,
        'priority': 'exact_common_dataflow_ancestor',
        'tie_policy': 'incumbent',
    },)
    assert graph.nodes[40]['attributes']['initial_value_id'] == 10
    assert _repair_missing_phi_initial_identities(graph) == ()


def test_equal_phi_initial_candidates_do_not_replace_missing_incumbent():
    graph = nx.DiGraph()
    graph.graph['identity_table'] = {'value': (10, 11, 20, 40)}
    graph.add_node(10, value_id=10, type='Input', parents=[])
    graph.add_node(11, value_id=11, type='Input', parents=[])
    graph.add_node(20, value_id=20, type='Add', parents=[
        (10, 'arg:0'), (11, 'arg:1'),
    ])
    graph.add_node(30, value_id=30, type='Add', parents=[
        (10, 'arg:0'), (11, 'arg:1'),
    ])
    graph.add_node(40, value_id=40, type='Phi', parents=[
        (20, 'body'), (30, 'orelse'),
    ], attributes={
        'binding_name': 'value', 'initial_value_id': 99,
    })

    assert _repair_missing_phi_initial_identities(graph) == ()
    assert graph.nodes[40]['attributes']['initial_value_id'] == 99
    assert graph.graph['unresolved_phi_initial_identities'] == [{
        'phi_value_id': 40,
        'binding_name': 'value',
        'missing_initial_value_id': 99,
        'candidate_value_ids': (10, 11),
        'reason': 'equal_priority_candidates',
        'tie_policy': 'incumbent',
    }]
    assert _repair_missing_phi_initial_identities(graph) == ()
    assert len(graph.graph['unresolved_phi_initial_identities']) == 1


def test_phi_initial_repair_updates_already_planned_control_identity():
    from src.compiler.control_source import (
        ConditionalBlock, ControlProgram, StatementBlock,
    )

    conditional = ConditionalBlock(
        1,
        StatementBlock(('body',)),
        StatementBlock(('orelse',)),
        carried_aliases=((261, 298, 260, 262),),
    )
    control = ControlProgram(conditional)
    repaired = _apply_phi_initial_identity_repairs_to_control(control, ({
        'phi_value_id': 262,
        'missing_initial_value_id': 260,
        'resident_initial_value_id': 256,
    },))

    assert control.root.carried_aliases == ((261, 298, 260, 262),)
    assert repaired.root.carried_aliases == ((261, 298, 256, 262),)


def test_conditional_without_reducer_phi_gets_no_invented_merge():
    """Merges are the reducer's Phis; none is synthesized from name history.

    This graph has no reducer Phi for ``dt_cap``.  The planner used to invent
    one from the name's identity history, the rule that bound a continue
    arm's fall-through update as an if-merge (``if dt > 0.2: dt = dt * 0.5;
    continue`` then ``dt = dt * 1.5``) and lost the loop update.
    """
    conditional = ast.parse(
        "if ready:\n"
        "    dt_cap = lattice_value\n"
    ).body[0]
    graph = nx.DiGraph()
    graph.graph["source_control_records"] = {
        10: {"expression": conditional, "predicate_id": 1},
    }
    # The reducer retained the incumbent name history but the branch performs
    # a pure alias assignment, so the RHS has no entry under ``dt_cap``.
    graph.graph["identity_table"] = {
        "dt_cap": (2,),
        "lattice_value": (3,),
    }
    graph.add_node(
        1, value_id=1, type="Input", expr_obj=conditional.test,
        parents=[],
    )
    graph.add_node(2, value_id=2, type="Input", parents=[])
    graph.add_node(
        3, value_id=3, type="floor",
        parents=[(2, "value")],
    )
    graph.add_edge(2, 3)
    graph.add_node(10, value_id=10, type="If", expr_obj=conditional,
                   parents=[(1, "test")])
    region = nx.DiGraph()
    region.graph["deployment_nodes"] = (1,)

    programs = _ordinary_conditional_control_programs(
        SimpleNamespace(G=graph), (0,), (SimpleNamespace(G=region),),
    )

    assert len(programs) == 1
    assert isinstance(programs[0].root, SequenceBlock)
    carried = next(
        block.carried_aliases
        for block in programs[0].root.blocks
        if isinstance(block, ConditionalBlock)
    )
    assert carried == ()
    assert "synthesized_conditional_merge_receipts" not in graph.graph


def test_represented_loop_conditional_gains_missing_alias_and_keeps_incumbent():
    resident = ConditionalBlock(
        10,
        StatementBlock(("resident-body",)),
        source_node_id=90,
        carried_aliases=((7, 6, 6, 8),),
    )
    program = ControlProgram(WhileBlock(
        predicate_value_id=20,
        condition=StatementBlock(("condition",)),
        body=SequenceBlock((resident,)),
    ))
    candidate = ControlProgram(SequenceBlock((ConditionalBlock(
        10,
        StatementBlock(("candidate-body",)),
        predicate_expression=ControlExpression("value", value_id=10),
        source_node_id=90,
        carried_aliases=(
            (70, 60, 60, 8),
            (3, 2, 2, 3),
        ),
    ),)))

    enriched, receipts = enrich_represented_conditionals(
        program, (candidate,),
    )

    conditional = enriched.root.body.blocks[0]
    assert conditional.body.lines == ("resident-body",)
    assert conditional.predicate_expression.value_id == 10
    assert conditional.carried_aliases == (
        (7, 6, 6, 8),
        (3, 2, 2, 3),
    )
    assert [receipt["outcome"] for receipt in receipts] == [
        "conflicting_incumbent_retained",
        "candidate_added",
    ]
    assert all(receipt["tie_policy"] == "incumbent" for receipt in receipts)


def test_represented_conditional_does_not_merge_terminal_only_assignment():
    resident = ConditionalBlock(
        10,
        SequenceBlock((
            StatementBlock(("assigned-before-break",)),
            LoopControlBlock("break", site_node_id=91),
        )),
        source_node_id=90,
    )
    program = ControlProgram(WhileBlock(
        predicate_value_id=20,
        condition=StatementBlock(("condition",)),
        body=SequenceBlock((resident,)),
    ))
    candidate = ControlProgram(SequenceBlock((ConditionalBlock(
        10,
        StatementBlock(("candidate-body",)),
        source_node_id=90,
        carried_aliases=((3, 2, 2, 3),),
    ),)))

    enriched, receipts = enrich_represented_conditionals(
        program, (candidate,),
    )

    conditional = enriched.root.body.blocks[0]
    assert conditional.carried_aliases == ()
    assert receipts == ({
        "source_conditional_id": 90,
        "field": "carried_aliases",
        "key": 3,
        "incumbent": None,
        "candidate": (3, 2, 2, 3),
        "outcome": "terminal_only_update_not_merged",
        "terminal_arms": ("body",),
        "priority": "exact_lexical_fallthrough",
        "tie_policy": "incumbent",
    },)


def test_loop_snapshot_and_unique_conditional_continuation_get_distinct_carries():
    loop = WhileBlock(
        predicate_value_id=10,
        condition=StatementBlock(("condition",)),
        body=SequenceBlock((
            ConditionalBlock(
                11, StatementBlock(("first",)),
                carried_aliases=((21, 20, 20, 22),),
                source_node_id=90,
            ),
            ConditionalBlock(
                12, StatementBlock(("second",)),
                carried_aliases=((23, 22, 22, 24),),
                source_node_id=91,
            ),
        )),
        carried_aliases=((20, 1),),
        result_ports=((30, 1, 20),),
        source_loop_node_id=80,
    )

    deferred, deferred_receipts = enrich_represented_conditionals(
        ControlProgram(loop), (), enrich_loop_continuations=False,
    )
    assert deferred.root.carried_aliases == ((20, 1),)
    assert deferred_receipts == ()

    enriched, receipts = enrich_represented_conditionals(
        ControlProgram(loop), (),
    )

    assert enriched.root.carried_aliases == ((24, 1), (20, 1))
    assert receipts == ({
        "source_loop_node_id": 80,
        "snapshot_updated_value_id": 20,
        "continued_updated_value_id": 24,
        "initial_value_id": 1,
        "continuation_chain": (20, 22, 24),
        "outcome": "unique_continuation_added",
        "priority": "unique_conditional_continuation",
        "tie_policy": "incumbent",
    },)


# Retired with #1207 (cf57b8c1d): three tests of the AST/syntax branch reader
# (locationless ast helpers, the selected IfExp arm's expr_obj, deepcopy
# structural identity).  _branch_compartments now reads owner/arm edges only
# from ingested control activity in the identity book, so a hand-built graph
# of expr_obj nodes has no ingestion scope and those rules have no input left.
# Now covered by:
# - tests/test_source_control_activity.py::test_branch_membership_reader_uses_no_ast_metadata
#   (membership is unchanged with expr_obj/authored_expr_obj/source_span stripped);
# - control_activity.memberships' structurally-specialized-owner rule, driven by
#   tests/test_source_c_exceptions.py and tests/test_loop_composer.py::
#   test_structurally_selected_record_arm_is_not_rebuilt_as_runtime_control.
# Ticket af9c0cfd, case 348d0197.


def test_sequence_effect_index_preserves_nested_arm_ownership():
    outer = ast.parse('if ready:\n    if enabled:\n        log.append(1)\n    else:\n        log.append(2)\n').body[0]
    inner = outer.body[0]
    graph = nx.DiGraph()
    graph.graph['source_control_records'] = {
        10: {'expression': outer}, 20: {'expression': inner},
    }
    records = {
        30: {'expression': copy.deepcopy(inner.body[0].value)},
        40: {'expression': copy.deepcopy(inner.orelse[0].value)},
    }
    graph.graph['source_sequence_mutation_records'] = records
    _retain_source_sequence_mutation_records(graph)
    assert set(records[30]['branch_memberships']) == {(10, 'body'), (20, 'body')}
    assert set(records[40]['branch_memberships']) == {(10, 'body'), (20, 'orelse')}


def test_try_body_membership_is_not_invented_as_a_predicate_guard():
    source_try = ast.parse(
        "try:\n"
        "    values.append(item)\n"
        "finally:\n"
        "    release()\n"
    ).body[0]
    effect = source_try.body[0].value
    graph = nx.DiGraph()
    graph.add_node(10, expr_obj=source_try)
    graph.add_node(11, expr_obj=effect, value_id=11, attributes={})
    graph.graph["source_control_records"] = {
        10: {"expression": source_try, "predicate_id": None},
    }
    mutation = ControlSequenceMutation(
        sequence_value_id=20,
        operator="append",
        argument_value_ids=(21,),
        effect_node_id=11,
        policy="duplicates",
    )

    installed, shortfalls = _install_lexical_sequence_mutations(
        ControlProgram(SequenceBlock(())),
        SimpleNamespace(G=graph),
        (),
        extra_mutations=(mutation,),
    )

    assert shortfalls == ()
    assert installed.root == SequenceBlock((SequenceMutationBlock(mutation),))


def test_record_field_state_key_correlates_phi_and_setattr_history():
    graph = nx.DiGraph()
    graph.add_node(7, value_id=7, type="Input")
    graph.add_node(
        40,
        value_id=40,
        type="SetAttr",
        parents=[(7, "object"), (12, "value")],
        attributes={"attribute": "flag"},
    )
    graph.add_node(
        41,
        value_id=41,
        type="Phi",
        attributes={
            "binding_name": "field:7.flag",
            "record_field_state": (7, "flag"),
        },
    )
    node_by_value = {7: 7, 40: 40, 41: 41}

    assert _record_field_state_keys(graph, node_by_value, (40,)) == {
        (7, "flag")
    }
    assert _record_field_state_keys(graph, node_by_value, (41,)) == {
        (7, "flag")
    }


def test_exact_field_state_phi_suppresses_later_flat_setattr_history():
    conditional = ast.parse(
        "if ready:\n"
        "    ctrl.flag += 1\n"
    ).body[0]
    assignment = conditional.body[0]
    graph = nx.DiGraph()
    graph.graph["source_control_records"] = {
        10: {"expression": conditional, "predicate_id": 1},
    }
    graph.graph["identity_table"] = {"ctrl.flag": (40, 42)}
    graph.add_node(
        1, value_id=1, type="Input", expr_obj=conditional.test,
        parents=[],
    )
    graph.add_node(7, value_id=7, type="Input", parents=[])
    graph.add_node(12, value_id=12, type="Constant", parents=[])
    graph.add_node(
        40, value_id=40, type="SetAttr",
        attributes={"attribute": "flag"},
        parents=[(7, "object"), (12, "value")],
    )
    graph.add_node(
        41, value_id=41, type="Phi",
        attributes={
            "binding_name": "field:7.flag",
            "source_conditional_id": 9,
            "initial_value_id": 12,
            "record_field_state": (7, "flag"),
        },
        parents=[(12, "body"), (12, "orelse")],
    )
    graph.add_node(
        13, value_id=13, type="Add", expr_obj=assignment,
        parents=[(41, "lhs"), (12, "rhs")],
    )
    graph.add_node(
        42, value_id=42, type="SetAttr", expr_obj=assignment.target,
        attributes={"attribute": "flag"},
        parents=[(7, "object"), (13, "value")],
    )
    graph.add_node(
        10, value_id=10, type="If", expr_obj=conditional,
        parents=[(1, "test"), (13, "body")],
    )
    region = nx.DiGraph()
    region.graph["deployment_nodes"] = (1,)

    programs = _ordinary_conditional_control_programs(
        SimpleNamespace(G=graph), (0,), (SimpleNamespace(G=region),),
    )

    carried = next(
        block.carried_aliases
        for block in programs[0].root.blocks
        if isinstance(block, ConditionalBlock)
    )
    assert carried == ()
