from src.compiler.control_source import (
    ConditionalBlock, ControlProgram, ControlSequenceMutation, LoopControlBlock,
    SequenceBlock, SequenceMutationBlock, SequenceQueryBlock, StatementBlock,
)
from src.compiler.hierarchical_plan import PlanCall, PlanClosure
from src.compiler.precompile_to_ssa import _schedule_loop_callsites
import pytest


def test_query_waits_for_earlier_conditional_effect_and_its_predicate():
    append = SequenceMutationBlock(ControlSequenceMutation(30, 'append', (3,), 40))
    conditional = ConditionalBlock(10, SequenceBlock((append,)), source_node_id=11)
    query = SequenceQueryBlock(50, 30, 'truth', source_call_node_id=51)
    producer = StatementBlock(('__scheduled_region_0__',))
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((conditional, query, producer)), region_indices=(0,)),
        PlanClosure('root', (), ()), {0: ((1,), (10,))},
    )
    assert scheduled.root.blocks == (producer, conditional, query)


def test_initial_sequence_read_does_not_depend_on_later_clear():
    query = SequenceQueryBlock(50, 30, 'truth', source_call_node_id=51)
    clear = SequenceMutationBlock(ControlSequenceMutation(30, 'clear', (), 40))
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((query, clear))), PlanClosure('root', (), ()), {},
    )
    assert scheduled.root.blocks == (query, clear)


def test_snapshot_reads_source_before_later_mutation():
    snapshot = SequenceMutationBlock(ControlSequenceMutation(31, 'replace', (30,), 31))
    query = SequenceQueryBlock(50, 31, 'length', source_call_node_id=51)
    append = SequenceMutationBlock(ControlSequenceMutation(30, 'append', (3,), 40))
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((snapshot, query, append))),
        PlanClosure('root', (), ()), {},
    )
    assert scheduled.root.blocks == (snapshot, query, append)


def test_accept_call_does_not_pass_continue_waiting_for_predicate():
    terminal = LoopControlBlock('continue', predicate_value_id=10, site_node_id=12)
    call = StatementBlock(('__plan_callsite_20__',))
    producer = StatementBlock(('__scheduled_region_0__',))
    hierarchy = PlanClosure('root', (), (
        PlanCall(20, PlanClosure('mutate', (), ()), argument_value_ids=(), result_value_ids=()),
    ))
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((terminal, call, producer)), region_indices=(0,)),
        hierarchy, {0: ((1,), (10,))},
    )
    assert scheduled.root.blocks == (producer, terminal, call)


def test_call_that_produces_terminal_guard_moves_before_that_guard():
    """A predicate call is evaluation of the guard, not later fallthrough."""
    terminal = ConditionalBlock(
        3,
        SequenceBlock((LoopControlBlock(
            "return", return_value_ids=(5,), site_node_id=4,
        ),)),
        source_node_id=4,
    )
    call = StatementBlock(("__plan_callsite_3__",))
    hierarchy = PlanClosure("root", (), (
        PlanCall(
            3,
            PlanClosure("LiveScopeProjection_excludes__excludes", (), ()),
            argument_bindings=((0, 10), (1, 11)),
            result_bindings=((12, 3),),
        ),
    ))

    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((terminal, call))), hierarchy, {},
    )

    assert scheduled.root.blocks == (call, terminal)


def test_pure_hierarchy_rank_cannot_force_predicate_after_accept_call():
    append = SequenceMutationBlock(ControlSequenceMutation(30, 'append', (3,), 40))
    conditional = ConditionalBlock(10, SequenceBlock((append,)), source_node_id=11)
    query = SequenceQueryBlock(50, 30, 'truth', source_call_node_id=51)
    terminal = LoopControlBlock('continue', predicate_value_id=50, site_node_id=12)
    call = StatementBlock(('__plan_callsite_20__',))
    accept = StatementBlock(('__scheduled_region_1__',))
    predicate = StatementBlock(('__scheduled_region_0__',))
    hierarchy = PlanClosure('root', (), (
        PlanCall(20, PlanClosure('mutate', (), ()), result_value_ids=(21,)),
        PlanClosure('region_1', (), ()), PlanClosure('region_0', (), ()),
    ))
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((conditional, query, terminal, call, accept, predicate)),
                       region_indices=(0, 1)),
        hierarchy, {0: ((1,), (10,)), 1: ((21,), (22,))},
        pure_region_indices=frozenset({0, 1}),
    )
    assert scheduled.root.blocks == (predicate, conditional, query, terminal, call, accept)


def test_flat_hierarchy_order_does_not_cross_a_terminal_control_boundary():
    region = lambda i: StatementBlock((f'__scheduled_region_{i}__',))
    before = region(1)
    terminal = LoopControlBlock('return', return_value_ids=(30,), site_node_id=31)
    call = StatementBlock(('__plan_callsite_20__',))
    after = region(0)
    hierarchy = PlanClosure('root', (), (
        PlanCall(20, PlanClosure('late_value', (), ()), result_value_ids=(10,)),
        PlanClosure('region_0', (), ()),
        PlanClosure('region_1', (), ()),
    ))
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((before, terminal, call, after)), region_indices=(0, 1)),
        hierarchy,
        {0: ((10,), (20,)), 1: ((), (30,))},
    )
    assert scheduled.root.blocks == (before, terminal, call, after)


def test_conditional_predicate_query_reads_before_its_arm_write():
    """The predicate is evaluated before its branch runs (9ce3e1a7f).

    The query producing the conditional's predicate sits after the
    ConditionalBlock in the run, and the arm appends to the arena the query
    reads.  The scheduler visits a statement's value producers before it,
    so the query reads the arena before the arm writes it: no conflict.
    """
    append = SequenceMutationBlock(ControlSequenceMutation(30, 'append', (3,), 40))
    conditional = ConditionalBlock(50, SequenceBlock((append,)), source_node_id=11)
    query = SequenceQueryBlock(50, 30, 'truth', source_call_node_id=51)
    scheduled, _ = _schedule_loop_callsites(
        ControlProgram(SequenceBlock((conditional, query))), PlanClosure('root', (), ()), {},
    )
    assert scheduled.root.blocks == (query, conditional)


def test_conflicting_effect_and_value_orders_are_a_diagnostic():
    """A region deleting from table 30 consumes a later query of table 30.

    The query's result id (50) follows the deletion's effect id (45), so the
    query reads after the region that carries the deletion; the region also
    consumes that query's value.  The cycle is genuine and lowering refuses.
    """
    query = SequenceQueryBlock(50, 30, 'truth', source_call_node_id=51)
    region = StatementBlock(('__scheduled_region_0__',))
    with pytest.raises(ValueError, match='control effect order conflicts') as caught:
        _schedule_loop_callsites(
            ControlProgram(SequenceBlock((query, region)), region_indices=(0,)),
            PlanClosure('root', (), ()), {0: ((50,), (60,))},
            table_region_operations={0: (('delete', (45, 7, 30)),)},
        )
    message = str(caught.value)
    assert "('value', 50)" in message
    assert "('sequence_delete_raw', 30)" in message


def test_synthetic_device_scalar_nodes_are_named_in_the_graphs_own_scope():
    """The throwaway Input/Item/Call chain is added to the real graph, so the
    graph's own identity scope names each node DERIVED from the scratch-scope
    cell that roots it -- ``node_identity_cell`` never needs its Unsourced
    fallback for them."""
    from src.common.tensors.topological_reducer import node_identity_cell
    from src.compiler.concordance_declarations import (
        INGESTION_VALUE, NodeFact, PLANNER_STRUCTURAL_FOLD,
        INGEST_SOURCE,
    )
    from src.compiler.glsl_deployment_strategy import (
        _synthetic_device_scalar_shell,
    )
    from src.compiler.identity_concordance import (
        Mode, Novel, begin_identity_book, end_identity_book,
    )
    from src.transmogrifier.graph.memory_graph.helpers.networkx_emulation import (
        NetworkxEmulation,
    )

    book, token = begin_identity_book()
    try:
        scope = book.mint_scope("synthetic_test_ingestion", PLANNER_STRUCTURAL_FOLD)
        graph = NetworkxEmulation()
        graph.graph["ingestion_value_scope"] = scope
        graph.add_node(0, type="Const", op="Const", parents=[], children=[],
                       attributes={}, expr_obj=None)
        book.post(
            INGESTION_VALUE, (scope, 0), NodeFact("Const", "Const", ""),
            stage=PLANNER_STRUCTURAL_FOLD, provenance=Novel(INGEST_SOURCE, ()),
            mode=Mode.CONCORD,
        )
        _synthetic_device_scalar_shell(graph, 0)
        synthetic = [node for node in graph.nodes if node != 0]
        assert len(synthetic) == 3
        for node in synthetic:
            cell = node_identity_cell(graph, node)
            assert cell.page.name == INGESTION_VALUE.name
            assert cell.row == (scope, node)
            assert tuple(book.edges_into(cell)), node
    finally:
        end_identity_book(token)
