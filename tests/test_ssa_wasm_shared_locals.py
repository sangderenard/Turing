"""Values never alive together share one WebAssembly local under register reuse.

One local per SSA value exceeded the engine's limit (V8: "local count too
large") on a SymPy law whose powers the WASM identities expand into exact
signal cores: 106 source instructions became 132,647 locals. The SSA is
unchanged; only the emitted local numbering is shared.
"""

import re

from src.compiler.identity_concordance import begin_identity_book, end_identity_book
from src.compiler.ssa_wasm_backend import emit_ssa_function_to_wasm
from src.transmogrifier.ssa import BasicBlock, Function, IRModule, Instr, SSAValue
from tests.compiler_provenance_inputs import publish_authored_ssa
from tests.test_ssa_wasm_scalar_cfg import _run


def _emit(function, contract):
    module = IRModule({function.name: function})
    book, token = begin_identity_book()
    try:
        publish_authored_ssa(module.functions)
        module.metadata["identity_book"] = book
        return emit_ssa_function_to_wasm(module, function.name, work_contract=contract)
    finally:
        end_identity_book(token)


def _value_locals(artifact):
    return len(re.findall(r"\(local \$[ts]\d+ f64\)", artifact.wat))


def _chain(length):
    """x0 + 1 + 1 + ...: every value dies as the next is made."""
    x = SSAValue(0, "float64")
    one = SSAValue(1, "float64")
    instructions = [Instr("Const", [], one, attributes={"value": 1.0})]
    previous = x
    for k in range(length):
        result = SSAValue(2 + k, "float64")
        instructions.append(Instr("Add", [previous, one], result))
        previous = result
    instructions.append(Instr("Ret", [previous], None))
    return Function("chain", [x], {"entry": BasicBlock("entry", instructions)},
                    metadata={"argument_names": ("x",), "output_names": ("result",)})


def test_a_long_chain_needs_three_locals_and_computes_the_same():
    shared = _emit(_chain(60_000), "deploy")
    assert shared.complete, shared.shortfalls
    # x, the constant, and the running sum (a result never takes its own
    # operand's local)
    assert _value_locals(shared) == 3
    # V8's limit is 50,000 locals; the module above would have declared 60,002.
    # Run a shorter chain: the Node harness passes the binary on a command line.
    short = _emit(_chain(2_000), "deploy")
    assert _value_locals(short) == 3
    assert [row["values"] for row in _run(short, [[0.5], [-2.0]])["rows"]] == [
        [2_000.5], [1_998.0],
    ]


def test_the_prove_contract_keeps_one_local_per_value():
    separate = _emit(_chain(50), "prove")
    assert separate.complete, separate.shortfalls
    assert _value_locals(separate) == 52
    assert [row["values"] for row in _run(separate, [[1.0]])["rows"]] == [[51.0]]


def test_loop_phis_share_locals_without_breaking_the_parallel_copy():
    values = [SSAValue(i, "float64") for i in range(9)]
    count, zero, one, left, right, index, first, second, advanced = values
    condition = SSAValue(9, "bool")
    function = Function("swap", [count], {
        "entry": BasicBlock("entry", [
            Instr("Const", [], zero, attributes={"value": 0.0}),
            Instr("Const", [], one, attributes={"value": 1.0}),
            Instr("Const", [], left, attributes={"value": 4.0}),
            Instr("Const", [], right, attributes={"value": 9.0}),
            Instr("Br", [], None, attributes={"target": "header"}),
        ]),
        "header": BasicBlock("header", [
            Instr("Phi", [zero, advanced], index,
                  attributes={"incoming_blocks": ("entry", "body")}),
            Instr("Phi", [left, second], first,
                  attributes={"incoming_blocks": ("entry", "body")}),
            Instr("Phi", [right, first], second,
                  attributes={"incoming_blocks": ("entry", "body")}),
            Instr("Lt", [index, count], condition),
            Instr("CondBr", [condition], None, attributes={
                "true_target": "body", "false_target": "exit",
            }),
        ]),
        "body": BasicBlock("body", [
            Instr("Add", [index, one], advanced),
            Instr("Br", [], None, attributes={"target": "header"}),
        ]),
        "exit": BasicBlock("exit", [Instr("Ret", [first, second], None)]),
    })
    artifact = _emit(function, "deploy")
    assert artifact.complete, artifact.shortfalls
    assert _value_locals(artifact) < 10
    result = _run(artifact, [[0], [1], [2], [7], [0]])
    assert [row["values"] for row in result["rows"]] == [
        [4, 9], [9, 4], [4, 9], [9, 4], [4, 9],
    ]
