"""A ``@dataclass`` instance as a mutable object in a compiled program.

Every engine_toy object a Nodus Python row reaches is a dataclass whose
methods store into ``self``.  Each program here constructs one, lets a call
store into it, and reads it afterwards.  Each must lower, emit complete LLVM,
and answer exactly as Python does, in value and in class.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_llvm_backend import (
    compile_artifact, emit_ssa_function_to_llvm, prepare_artifact_execution,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "extraction_contracts" / "program_extraction.yaml"

INTS = (-3, 0, 4, 11)
FLOATS = (-1., .5, 2.5, 300.)


def _answers_as_python(source, kinds, name, directory, *, contract=None):
    """Compile ``root`` and compare it with Python over a grid of ports."""

    if contract is None:
        contract = ExtractionContract(CONTRACT)
    module, outputs, exports = lower_ast_source_to_ssa(
        source, "root", name=name, source_module=name,
        extraction_contract=contract.with_program_abi({
            "records": {}, "bindings": [], "values": [
                {
                    "function": "root", "parameter": parameter,
                    "storage": "scalar", "dtype": dtype, "rank": 0,
                    "python_type": (
                        "builtins.float" if dtype == "float64"
                        else "builtins.int"
                    ),
                }
                for parameter, dtype in kinds.items()
            ],
        }),
        progress=lambda _message: None, progress_bars=False,
    )
    artifact = emit_ssa_function_to_llvm(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    built = compile_artifact(artifact, directory=directory)
    parameters = dict(module.functions[exports[0]].metadata["parameter_names"])
    output_ids = [int(value.id) for value in outputs[exports[0]]]
    namespace = {"__name__": name}
    exec(compile(source, name, "exec"), namespace)
    for combination in itertools.product(*(
        FLOATS if dtype == "float64" else INTS for dtype in kinds.values()
    )):
        arguments = dict(zip(kinds, combination))
        expected = namespace["root"](**arguments)
        if not isinstance(expected, tuple):
            expected = (expected,)
        run = prepare_artifact_execution(built, {
            parameters[key]: np.array([value])
            for key, value in arguments.items() if key in parameters
        }).run()
        actual = tuple(
            np.asarray(run.buffers[value_id]).reshape(-1)[0].item()
            for value_id in output_ids
        )
        assert actual == expected, arguments
        assert list(map(type, actual)) == list(map(type, expected)), arguments
    return module


ACCOUNT = '''
from dataclasses import dataclass
@dataclass
class Acc:
    total: int
def add(acc: Acc, v: int) -> int:
    acc.total = acc.total + v
    return acc.total
'''

ACCOUNT_WITH_INIT = '''
class Acc:
    def __init__(self, start: int):
        self.total = start
def add(acc: Acc, v: int) -> int:
    acc.total = acc.total + v
    return acc.total
'''

READ_BETWEEN_CALLS = '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    add(acc, b)
    first = acc.total
    add(acc, b)
    return first * 1000 + acc.total
'''

READ_IN_LOOP = '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    t = 0
    for _ in range(3):
        t = t * 10 + acc.total
        add(acc, b)
    return t
'''


def test_method_store_then_field_read(tmp_path):
    # Refused (record_stored_by_call), then, with the fields on slots,
    # refused again: the method's receiver formal is also the storage of its
    # one used field, and the caller's record handle was given that field's
    # dtype and rank.  ``oil_l`` is supplied and ``temp_k`` is a default.
    _answers_as_python('''
from dataclasses import dataclass
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return 1.
def root(dt):
    pack = Pack(oil_l=360.)
    pack.step(dt, 2.)
    return (pack.oil_l * 2., pack.temp_k)
''', {"dt": "float64"}, "row_method_store", tmp_path)


@pytest.mark.parametrize("body", [
    '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    add(acc, b)
    return acc.total * 100 + a
''',
    '''
def root(a: int, b: int) -> int:
    p = Acc(a)
    q = Acc(a)
    add(p, b)
    return p.total * 100 + q.total
''',
], ids=["argument_kept", "two_from_one_value"])
def test_construction_has_its_own_storage(body, tmp_path):
    # The record literal's field was the caller's own ``a``: the store
    # through the record changed ``a`` (a=-3, b=4 gave 101, Python 97), and
    # the second record with it.
    _answers_as_python(
        ACCOUNT + body, {"a": "int64", "b": "int64"}, "row_own_storage",
        tmp_path,
    )


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "authored_init"])
@pytest.mark.parametrize("body", [READ_BETWEEN_CALLS, READ_IN_LOOP],
                         ids=["sequence", "loop"])
def test_field_read_stands_before_the_next_storing_call(prelude, body, tmp_path):
    # The reload was placed at the value's first use, after the second
    # storing call, so the earlier read answered the later state.  This was
    # wrong for an authored ``__init__`` before dataclasses were carried.
    _answers_as_python(
        prelude + body, {"a": "int64", "b": "int64"}, "row_read_order",
        tmp_path,
    )


@pytest.mark.parametrize("body", [
    '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    old = acc
    add(acc, b)
    acc = Acc(b * 3)
    return old.total * 100 + acc.total
''',
    '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    old = acc
    t = 0
    for _ in range(3):
        t = t * 10 + old.total
        add(acc, b)
    return t
''',
], ids=["then_rebound", "in_loop"])
def test_alias_reads_the_stored_record(body, tmp_path):
    _answers_as_python(
        ACCOUNT + body, {"a": "int64", "b": "int64"}, "row_alias", tmp_path,
    )


CONSTANT_ARGUMENT = '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    add(acc, 5)
    return acc.total * 100 + b
'''
STORE_IN_ONE_ARM = '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    if a > b:
        add(acc, 5)
    return acc.total * 100 + a
'''
MERGED_READ = '''
def root(a: int, b: int) -> int:
    if a > b:
        acc = Acc(a)
    else:
        acc = Acc(b * 2)
    return acc.total * 100 + a
'''
MERGED_STORE = '''
def root(a: int, b: int) -> int:
    if a > b:
        acc = Acc(a)
    else:
        acc = Acc(b * 2)
    add(acc, 5)
    return acc.total * 100 + a
'''
REBOUND_IN_ONE_ARM = '''
def root(a: int, b: int) -> int:
    acc = Acc(a)
    add(acc, b)
    if a > b:
        acc = Acc(b * 2)
    return acc.total * 100 + a
'''


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "authored_init"])
@pytest.mark.parametrize("body", [CONSTANT_ARGUMENT, MERGED_READ, MERGED_STORE],
                         ids=["constant_argument", "merged_read", "merged_store"])
def test_store_reaches_the_object_the_name_holds(prelude, body, tmp_path):
    # Constant argument: ``__init__``'s authored receiver and ``add``'s
    # linked field column named one caller value as two owners, and the store
    # went to a slot nobody reads.  Merge: the read took the last arm's
    # object in both arms.  Both were wrong for an authored ``__init__``.
    _answers_as_python(
        prelude + body, {"a": "int64", "b": "int64"}, "row_named_object",
        tmp_path,
    )


@pytest.mark.parametrize("body", [STORE_IN_ONE_ARM, REBOUND_IN_ONE_ARM],
                         ids=["store_in_one_arm", "rebound_in_one_arm"])
def test_object_changed_in_one_arm(body, tmp_path):
    _answers_as_python(
        ACCOUNT + body, {"a": "int64", "b": "int64"}, "row_one_arm", tmp_path,
    )


def test_constructed_object_in_a_dataclass_field(tmp_path):
    # ``Acc`` is built by its ``__init__`` because ``add`` stores into it;
    # ``Box``'s literal asked that child for a row handle and refused.
    _answers_as_python(ACCOUNT + '''
@dataclass
class Box:
    acc: Acc
def root(a: int, b: int) -> int:
    box = Box(Acc(a))
    return box.acc.total * 100 + b
''', {"a": "int64", "b": "int64"}, "row_nested_object", tmp_path)


LOOP_THEN_READ = '''
def root(a: int, b: int) -> int:
    p = Acc(a)
    t = 0
    for i in range(3):
        t = t * 10 + p.total
        add(p, b)
    return t * 100 + p.total
'''

LOOP_READS_THEN_STORE = '''
def root(a: int, b: int) -> int:
    p = Acc(a)
    t = 0
    for i in range(3):
        t = t * 10 + p.total
    add(p, b)
    return t * 100 + p.total
'''

LOOP_IN_LOOP = '''
def root(a: int, b: int) -> int:
    p = Acc(a)
    t = 0
    for i in range(2):
        t = t * 7 + p.total
        for j in range(2):
            add(p, b)
            t = t + p.total
    return t * 100 + p.total
'''

STORE_AFTER_THE_LOOP = '''
def root(a: int, b: int) -> int:
    p = Acc(a)
    for i in range(2):
        add(p, b)
    n = p.total
    add(p, 5)
    return p.total * 100 + n
'''


@pytest.mark.parametrize("made", ["constructed", "returned"])
@pytest.mark.parametrize("body", [
    LOOP_THEN_READ, LOOP_READS_THEN_STORE, LOOP_IN_LOOP, STORE_AFTER_THE_LOOP,
], ids=["read_then_store", "reads_only", "nested", "store_after"])
def test_reads_and_stores_around_a_loop_keep_their_order(body, made, tmp_path):
    # An unrolled loop's copies have later graph ids than the code after the
    # loop, so ids are not the order: the read after ``read_then_store``'s
    # loop was loaded before all three stores (12 of 16 wrong).
    if made == "returned":
        body = MAKE + body.replace("Acc(a)", "make(a)")
    _answers_as_python(ACCOUNT + body, {"a": "int64", "b": "int64"},
                       "row_loop_order", tmp_path)


MAKE = '''
def make(v: int) -> Acc:
    return Acc(v)
def outer(v: int) -> Acc:
    acc = make(v)
    add(acc, 7)
    return acc
'''


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body", [
    # Stored into: the slot was split and the store lost (12 wrong).
    "    p = make(a)\n    add(p, b)\n    return p.total * 100 + a\n",
    # The old value kept: both reads were the live slot (12 wrong).
    "    p = make(a)\n    n = p.total\n    add(p, b)\n"
    "    return p.total * 100 + n\n",
    # Written directly: the write was dropped (12 wrong).
    "    p = make(a)\n    n = p.total\n    p.total = n + b\n"
    "    return p.total * 100 + n\n",
    # Two objects of one factory are two objects.
    "    p = make(a)\n    q = make(a)\n    add(q, b)\n"
    "    return p.total * 100 + q.total\n",
    # An unrolled call reaches the function its authored call reaches.
    "    t = 0\n    for i in range(3):\n        p = make(i + a)\n"
    "        add(p, b)\n        t = t * 10 + p.total\n    return t\n",
    # The object itself is returned, not the value of its one field.
    "    p = outer(a)\n    add(p, b)\n    return p.total * 100 + a\n",
], ids=["stored", "kept_value", "written", "two_objects", "in_a_loop",
        "through_two_functions"])
def test_object_a_function_returns(prelude, body, tmp_path):
    _answers_as_python(
        prelude + MAKE + "def root(a: int, b: int) -> int:\n" + body,
        {"a": "int64", "b": "int64"}, "row_returned_object", tmp_path)


PEEK = '''
def peek(acc: Acc) -> int:
    return acc.total
def rep(acc: Acc, by: int) -> int:
    for i in range(3):
        acc.total = acc.total * 2 + by
    return acc.total
'''


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body", [
    # The write was a value version only; no call saw it (12 of 16 wrong,
    # even for a callee that only reads).
    "    p.total = p.total + b\n    return peek(p) * 100 + a\n",
    "    p.total = p.total + b\n    add(p, 5)\n    return p.total\n",
    "    if b > 0:\n        p.total = p.total + b\n    else:\n"
    "        p.total = p.total - 7\n    return peek(p) * 100 + p.total\n",
    # An unrolled copy of the write has no consumer and was deleted.
    "    for i in range(3):\n        p.total = p.total + b\n"
    "        add(p, 1)\n    return p.total\n",
    "    for i in range(3):\n        if i > 0:\n"
    "            p.total = p.total + b\n        add(p, 1)\n"
    "    return p.total\n",
    "    n = rep(p, b)\n    return n * 100 + p.total\n",
], ids=["read", "stored", "arms", "loop", "loop_arm", "parameter_loop"])
def test_direct_write_reaches_the_next_call(prelude, body, tmp_path):
    _answers_as_python(
        prelude + PEEK + "def root(a: int, b: int) -> int:\n    p = Acc(a)\n"
        + body, {"a": "int64", "b": "int64"}, "row_direct_write", tmp_path)


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body", [
    # ``n`` was the live slot and read what the later call stored.
    "    n = add(p, b)\n    add(p, 5)\n    return p.total * 100 + n\n",
    "    n = peek(p)\n    p.total = p.total + b\n"
    "    return peek(p) * 100 + n\n",
    # Every iteration's first call ran before any iteration's second.
    "    s = 0\n    for i in range(3):\n        n = add(p, b)\n"
    "        add(p, 1)\n        s = s * 10 + n\n"
    "    return s * 100 + p.total\n",
], ids=["later_call", "later_write", "loop"])
def test_returned_field_keeps_the_value_it_was_returned_with(
        prelude, body, tmp_path):
    _answers_as_python(
        prelude + PEEK + "def root(a: int, b: int) -> int:\n    p = Acc(a)\n"
        + body, {"a": "int64", "b": "int64"}, "row_kept_result", tmp_path)


BOX = '''
from dataclasses import dataclass
@dataclass
class Box:
    acc: Acc
def look(box: Box) -> int:
    return box.acc.total
def touch(box: Box, v: int):
    box.acc.total = box.acc.total + v
'''


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body", [
    # Only a plain name was marked as stored into: ``box.acc.total`` answered
    # the construction's value (12 of 16 wrong at 909ec9241).
    "    add(box.acc, b)\n    return box.acc.total * 100 + acc.total\n",
    "    add(acc, b)\n    return look(box) * 100 + a\n",
    "    t = 0\n    for i in range(3):\n        t = t * 10 + box.acc.total\n"
    "        add(box.acc, b)\n    return t * 100 + box.acc.total\n",
    "    box.acc.total = box.acc.total + b\n    add(box.acc, 1)\n"
    "    return acc.total * 100 + a\n",
    # The callee's write had no destination and the callee was empty.
    "    touch(box, b)\n    return acc.total * 100 + a\n",
], ids=["stored", "stored_before_look", "loop", "written", "callee_writes"])
def test_object_held_by_another_object(prelude, body, tmp_path):
    _answers_as_python(
        prelude + BOX + "def root(a: int, b: int) -> int:\n    acc = Acc(a)\n"
        "    box = Box(acc)\n" + body,
        {"a": "int64", "b": "int64"}, "row_held_object", tmp_path)


def test_state_stepped_in_a_loop(tmp_path):
    _answers_as_python(ACCOUNT + '''
def step(acc: Acc, v: int) -> Acc:
    return Acc(acc.total + v)
def root(a: int, b: int) -> int:
    p = Acc(a)
    for i in range(3):
        add(p, 1)
        p = step(p, b)
    return p.total * 100 + a
''', {"a": "int64", "b": "int64"}, "row_stepped_state", tmp_path)


PICK = '''    if a > b:
        acc = p
    else:
        acc = q
'''


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body, reason", [
    # A branch or a loop selects field values, not the object.  Each of these
    # answered wrongly, also for a written ``__init__`` before this work.
    (PICK + "    add(acc, 5)\n    return p.total\n", "merged_object_alias"),
    (PICK + "    add(p, 5)\n    return acc.total\n", "merged_object_alias"),
    (PICK + "    acc.total = acc.total + 1\n    return acc.total\n",
     "merged_object_write"),
    ("    acc = p\n    t = 0\n    for i in range(3):\n"
     "        t = t * 10 + acc.total\n        acc = q\n    return t\n",
     "loop_carried_object"),
], ids=["store_then_other_name", "store_then_merged_name", "written",
        "rebound_in_loop"])
def test_selected_object_is_refused_not_misread(prelude, body, reason):
    with pytest.raises(ValueError, match=reason):
        lower_ast_source_to_ssa(
            prelude + "def root(a: int, b: int) -> int:\n    p = Acc(a)\n"
            "    q = Acc(b * 2)\n" + body,
            "root", name="row_selected_object",
            extraction_contract=str(CONTRACT),
            progress=lambda _message: None)


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body", [
    # Right at 618cfe89a, wrong from fc4352d62 to 76b49f39d: the read was the
    # caller's storage and was made after the store.
    "    n = q.total\n    add(q, v)\n    return n\n",
    "    n = q.total\n    add(q, v)\n    return q.total * 100 + n\n",
    "    n = q.total\n    q.total = v * 3\n    return q.total * 100 + n\n",
    "    t = 0\n    for i in range(3):\n        t = t * 10 + q.total\n"
    "        add(q, v)\n    return t * 100 + q.total\n",
], ids=["returned", "store", "write", "loop"])
def test_parameter_field_read_before_a_store(prelude, body, tmp_path):
    _answers_as_python(
        prelude + "def wr(q: Acc, v: int) -> int:\n" + body
        + "def root(a: int, b: int) -> int:\n    q = Acc(a)\n"
        "    return wr(q, b) * 100 + q.total\n",
        {"a": "int64", "b": "int64"}, "row_parameter_read", tmp_path)


COUNTER = '''
from dataclasses import dataclass
@dataclass
class Counter:
    n: int
    k: int
    def bump(self, v: int) -> None:
        self.n = self.n + v
    def other(self, v: int) -> None:
        self.k = self.k * 2 + v
    def go(self, v: int) -> int:
'''


@pytest.mark.parametrize("body", [
    "        was = self.n\n        self.bump(v)\n        mid = self.n\n"
    "        self.bump(1)\n        return (self.n * 10 + mid) * 10 + was\n",
    "        t = 0\n        for i in range(v):\n            was = self.n\n"
    "            self.bump(1)\n            t = t + was\n"
    "        return t * 100 + self.n\n",
    # ``other`` stores another field: nothing to stay ahead of.
    "        was = self.n\n        self.other(v)\n"
    "        return self.n * 100 + was + self.k\n",
], ids=["two_calls", "loop", "other_field"])
def test_method_field_read_before_a_storing_method(body, tmp_path):
    _answers_as_python(
        COUNTER + body + "def root(a: int, b: int) -> int:\n"
        "    c = Counter(a, b)\n    return c.go(b) * 100 + c.n\n",
        {"a": "int64", "b": "int64"}, "row_method_read", tmp_path)


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body", [
    "    box.acc.total = box.acc.total + v\n    return box.acc.total * 2\n",
    "    n = box.acc.total\n    add(box.acc, v)\n"
    "    return box.acc.total * 2 + n\n",
    "    q = box.acc\n    n = q.total\n    q.total = n + v\n"
    "    return box.acc.total * 100 + n\n",
    "    return add(box.acc, v)\n",
    "    box.acc.total = v\n    return v\n",
], ids=["write_read", "store_read", "named", "passed_on", "only_written"])
def test_parameter_that_holds_an_object(prelude, body, tmp_path):
    _answers_as_python(
        prelude + BOX + "def wr(box: Box, v: int) -> int:\n" + body
        + "def root(a: int, b: int) -> int:\n    box = Box(Acc(a))\n"
        "    n = wr(box, b)\n    return box.acc.total * 100 + n\n",
        {"a": "int64", "b": "int64"}, "row_parameter_holds", tmp_path)


@pytest.mark.parametrize("callee", [
    # A held object that left the callee's sight was taken as a plain read,
    # so ``wr`` stored nothing and the caller kept its first value.
    "def wr(box: Box, v: int) -> int:\n    q = box.acc\n    q.total = v\n"
    "    return v\n",
    "def wr(box: Box, v: int) -> int:\n    q = box.acc\n    add(q, v)\n"
    "    return v\n",
    "def wr(box: Box, v: int) -> int:\n    add(acc=box.acc, v=v)\n"
    "    return v\n",
    "def mid(box: Box, v: int) -> int:\n    return add(box.acc, v)\n"
    "def wr(box: Box, v: int) -> int:\n    return mid(box, v)\n",
    # Nothing is stored here: the read must stay as cheap and as right.
    "def seen(acc: Acc) -> int:\n    return acc.total\n"
    "def wr(box: Box, v: int) -> int:\n    return seen(box.acc) + v\n",
], ids=["named_write", "named_call", "keyword", "two_calls", "read_only"])
def test_held_object_that_leaves_its_field(callee, tmp_path):
    _answers_as_python(
        ACCOUNT + BOX + callee + "def root(a: int, b: int) -> int:\n"
        "    box = Box(Acc(a))\n    n = wr(box, b)\n"
        "    return box.acc.total * 100 + n\n",
        {"a": "int64", "b": "int64"}, "row_held_escape", tmp_path)


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
@pytest.mark.parametrize("body", [
    "    p = made(a)\n    add(p.acc, b)\n    return p.acc.total * 100 + a\n",
    "    q = made(a).acc\n    t = 0\n    for i in range(3):\n"
    "        t = t * 10 + q.total\n        add(q, b)\n"
    "    return t * 100 + q.total\n",
    "    p = made(a)\n    p.acc.total = p.acc.total + b\n"
    "    add(p.acc, 1)\n    return p.acc.total * 100 + a\n",
    "    p = made(a)\n    q = made(b)\n    add(p.acc, 5)\n"
    "    return p.acc.total * 100 + q.acc.total\n",
], ids=["stored", "loop", "written", "two"])
def test_field_of_factory_result(prelude, body, tmp_path):
    _answers_as_python(
        prelude + BOX + "def made(v: int) -> Box:\n    return Box(Acc(v))\n"
        "def root(a: int, b: int) -> int:\n" + body,
        {"a": "int64", "b": "int64"}, "row_factory_field", tmp_path)


RIG = '''
from dataclasses import dataclass
@dataclass
class Pack:
    oil: int
    temp: int
    def step(self, v: int) -> int:
        was = self.temp
        self.temp = self.temp + v
        self.oil = self.oil - 1
        return was
@dataclass
class Rig:
    pack: Pack
    def run(self, v: int) -> int:
        s = self.pack.step(v)
        return s * 10 + self.pack.temp
def cabinet(v: int, w: int) -> Rig:
    return Rig(Pack(v, w))
def root(a: int, b: int) -> int:
'''


@pytest.mark.parametrize("body", [
    "    rig = Rig(Pack(a, b))\n    s = rig.run(a)\n"
    "    return rig.pack.temp * 100 + s\n",
    # ``freight_lift_control.step``: ``pack = freight_lift_cabinet().hpu``.
    "    pack = cabinet(a, b).pack\n    n = pack.oil\n    s = pack.step(a)\n"
    "    return (pack.temp * 100 + s) * 100 + n * 10 + pack.oil\n",
], ids=["held", "factory"])
def test_method_of_a_held_object(body, tmp_path):
    _answers_as_python(RIG + body, {"a": "int64", "b": "int64"},
                       "row_held_method", tmp_path)


@pytest.mark.parametrize("body", [
    # The latch tested the first Load again and the loop never ended.
    "    while q.total < 9:\n        q.total = q.total + 2\n"
    "    return q.total\n",
    "    n = 0\n    while q.total < 9:\n        add(q, 2)\n"
    "        n = n + 1\n    return n\n",
    # The latch's test spans several blocks.
    "    i = 0\n    while q.total < 9 and i < 3:\n        add(q, 2)\n"
    "        i = i + 1\n    return i\n",
    # ``n`` was read before the loop: its test must not read again.
    "    n = q.total\n    t = 0\n    while t < n:\n        add(q, 1)\n"
    "        t = t + 1\n    return t\n",
], ids=["write", "call", "and", "named_before"])
def test_loop_test_reads_the_stored_field(body, tmp_path):
    _answers_as_python(
        ACCOUNT + "def wr(q: Acc, v: int) -> int:\n" + body
        + "def root(a: int, b: int) -> int:\n    q = Acc(a)\n"
        "    return wr(q, b) * 100 + q.total\n",
        {"a": "int64", "b": "int64"}, "row_loop_test", tmp_path)


@pytest.mark.parametrize("prelude", [ACCOUNT, ACCOUNT_WITH_INIT],
                         ids=["dataclass", "written_init"])
def test_loop_test_reads_a_constructed_object(prelude, tmp_path):
    _answers_as_python(
        prelude + "def root(a: int, b: int) -> int:\n    p = Acc(a)\n"
        "    while p.total < 9:\n        add(p, 2)\n"
        "    return p.total * 100 + b\n",
        {"a": "int64", "b": "int64"}, "row_loop_test_built", tmp_path)


POINT = '''
from dataclasses import dataclass
@dataclass
class Point:
    x: int
    y: int
def point(v: int) -> Point:
    return Point(v, v + 1)
def see(p: Point) -> int:
    return p.x * 3 + p.y
def root(a: int, b: int) -> int:
    p = point(a)
'''


@pytest.mark.parametrize("body", [
    # A write to a returned object was dropped (618cfe89a too).
    "    p.x = p.x + b\n    return see(p) * 10 + p.x\n",
    "    for i in range(3):\n        p.x = p.x + b\n"
    "    return p.x * 10 + p.y\n",
    "    for i in range(b):\n        p.x = p.x + 2\n"
    "    return p.x * 10 + p.y\n",
    "    while p.x < 9:\n        p.x = p.x + 2\n    return p.x * 10 + p.y\n",
], ids=["straight", "loop", "long_loop", "while"])
def test_write_to_a_returned_object(body, tmp_path):
    _answers_as_python(POINT + body, {"a": "int64", "b": "int64"},
                       "row_returned_write", tmp_path)


BIG = '''
from dataclasses import dataclass
@dataclass
class Duo:
    n: int
    k: int
@dataclass
class Big:
    k: int
    duo: Duo
    j: int
    acc: Acc
def put(d: Duo, v: int) -> int:
    d.n = d.n + v
    d.k = d.k * 2
    return d.n
def made(v: int, w: int) -> Big:
    return Big(v + 1, Duo(v, w), w * 3, Acc(v - w))
def root(a: int, b: int) -> int:
    p = made(a, b)
'''


@pytest.mark.parametrize("body", [
    "    s = put(p.duo, b)\n    add(p.acc, 5)\n"
    "    return ((p.k * 7 + p.duo.n) * 7 + p.duo.k) * 7 + p.j * 11"
    " + p.acc.total * 13 + s\n",
    "    q = made(b, a)\n    put(q.duo, 3)\n"
    "    return ((p.k * 7 + p.duo.n) * 7 + p.duo.k) * 7 + q.duo.n * 11"
    " + q.j * 13 + q.duo.k\n",
], ids=["one", "two"])
def test_factory_of_numbers_and_held_objects(body, tmp_path):
    _answers_as_python(ACCOUNT + BIG + body, {"a": "int64", "b": "int64"},
                       "row_mixed_factory", tmp_path)


MACHINE = '''
from dataclasses import dataclass, field
@dataclass
class Pack:
    oil_l: float = 0.
    temp_k: float = 293.15
    heat_w: float = 0.
    def step(self, dt, flow):
        self.temp_k += dt * flow
        return self.temp_k
@dataclass
class Machine:
    identity: str
    parts: list = field(default_factory=list)
    names: dict = field(default_factory=dict)
    hpu: HPU = None
def cabinet() -> Machine:
    m = Machine(identity="x", hpu=Pack(oil_l=360.))
    PARTS
    return m
def root(x, dt):
    pack = cabinet().hpu
    pack.temp_k = max(293.15, x)
    pack.heat_w = dt * 3.
    return (pack.oil_l * 2., pack.temp_k + pack.heat_w)
'''


@pytest.mark.parametrize("held", ["Pack", "Pack | None"],
                         ids=["plain", "optional"])
@pytest.mark.parametrize("parts", ["pass", "m.parts = [1, 2]"],
                         ids=["default", "assigned"])
def test_factory_with_list_and_optional_fields(held, parts, tmp_path):
    _answers_as_python(
        MACHINE.replace("HPU", held).replace("PARTS", parts),
        {"x": "float64", "dt": "float64"}, "row_machine", tmp_path)


LOT = '''
from dataclasses import dataclass, field
@dataclass
class Lot:
    n: int
    k: int
    parts: KIND = field(default_factory=MAKE)
def made(v: int) -> Lot:
    m = Lot(v, v + 1)
    m.parts = ROWS
    return m
'''


@pytest.mark.parametrize("kind, make, rows", [
    ("list", "list", "[v, 2, 7]"),
    ("dict", "dict", "{1: v, 2: 7}"),
    # Wrong 16 of 16 since 618cfe89a.
    ("list[int]", "list", "[v, 2, 7]"),
    ("dict[int, int]", "dict", "{1: v, 2: 7}"),
    ("list | None", "list", "[v, 2, 7]"),
], ids=["list", "dict", "list_int", "dict_int", "optional"])
@pytest.mark.parametrize("reader", [
    "def cnt(v: int) -> int:\n    m = made(v)\n    return len(m.parts)\n",
    "def cnt(v: int) -> int:\n    return len(made(v).parts)\n",
    "def cnt(v: int) -> int:\n    m = made(v)\n    if m.parts:\n"
    "        return 1\n    return 0\n",
], ids=["named", "direct", "truth"])
def test_collection_of_a_returned_object_is_refused(kind, make, rows, reader):
    """Its rows stay in the callee's frame: the caller read 0 rows."""

    source = LOT.replace("KIND", kind).replace("MAKE", make).replace(
        "ROWS", rows,
    ) + reader + (
        "def root(a: int, b: int) -> int:\n    return cnt(a) * 100 + b\n"
    )
    with pytest.raises(ValueError, match="returned_collection_read"):
        lower_ast_source_to_ssa(
            source, "root", name="row_returned_rows",
            extraction_contract=str(CONTRACT),
            progress=lambda _message: None, progress_bars=False,
        )


def test_rebound_list_is_not_returned_using_the_constructors_storage():
    source = '''\
from dataclasses import dataclass

@dataclass
class Result:
    values: list[int]

def build(n: int) -> Result:
    result = Result([n])
    if n > 0:
        result.values = [n, n + 1]
    return result

def root(n: int) -> int:
    return len(build(n).values)
'''
    with pytest.raises(ValueError, match="returned_collection_read"):
        lower_ast_source_to_ssa(
            source, "root", name="rebound_list_return",
            extraction_contract=str(CONTRACT), progress=lambda _message: None,
            progress_bars=False,
        )


def test_loop_effect_keeps_the_list_bound_at_its_lexical_call():
    source = '''\
def root(n: int) -> int:
    total = 0
    for index in range(n):
        if index > 1:
            items = [index, index + 1]
            items.extend([index + 2])
            total += len(items) * 10 + items[-1]
            continue
        for column in range(2):
            items = [column]
            items.append(index + 3)
            total += len(items) * 10 + items[-1]
    return total
'''
    lower_ast_source_to_ssa(
        source, "root", name="lexical_mutation_receiver",
        extraction_contract=str(CONTRACT), stop_after_compilation_unit_plan=True,
        progress=lambda _message: None, progress_bars=False,
    )


@pytest.mark.parametrize("row_type, imported", [("list", False), ("list[Group]", False), ("list", True)])
def test_owned_record_list_crosses_the_return_frame(row_type, imported, tmp_path, monkeypatch):
    from src.compiler.concordance_declarations import SOURCE_CALL_POSITIONAL_FIELD_DEMAND
    from src.transmogrifier.ssa import sequence_member_roles

    source = f'''\
from dataclasses import dataclass

@dataclass
class Group:
    value: int

@dataclass
class Plan:
    groups: {row_type}
    serial: int

def build(n: int) -> Plan:
    plan = Plan([], n + 10)
    if n > 0:
        plan.groups.append(Group(n))
        plan.groups.append(Group(n + 20))
    return plan

def root(n: int) -> int:
    plan = build(n)
    result = -1
    for item in plan.groups:
        result = result * 13 + item.value
    return result
'''
    contract = None
    if imported:
        definitions, _, consumer = source.partition("def root(")
        builder = tmp_path / "owned_record_list_builder.py"
        builder.write_text(definitions, encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        source = f"from {builder.stem} import build\n\ndef root({consumer}"
        contract = ExtractionContract(CONTRACT).with_sources(((builder.stem, builder),))
    module = _answers_as_python(
        source, {"n": "int64"}, "owned_record_list_return", tmp_path, contract=contract,
    )
    book = module.metadata["identity_book"]
    assert any(row[-1] == "groups" for row in book.page(SOURCE_CALL_POSITIONAL_FIELD_DEMAND).rows())
    checked = set()
    for symbol, table in module.record_tables.items():
        for record in table.records.values():
            if record.identity.rsplit(".", 1)[-1] != "Plan":
                continue
            field, = (field for field in record.fields if field.name == "groups")
            descriptor = module.sequence_tables[symbol].by_id(field.sequence_id)
            assert descriptor.heap_owner_value_id in field.value_ids
            assert set(field.value_ids) == {
                member for member, claims in sequence_member_roles(descriptor).items()
                if any(role != ("handle",) for _sequence, role in claims)
            }
            checked.add(symbol)
    assert len(checked) >= 2


def test_repeated_reads_of_a_returned_list_keep_one_heap_owner(tmp_path):
    source = '''\
from dataclasses import dataclass

@dataclass
class Result:
    values: list[int]

def build(n: int) -> Result:
    result = Result([])
    if n > 0:
        result.values.append(n)
    return result

def root(n: int) -> int:
    result = build(n)
    if result.values:
        return result.values[0]
    return -1
'''
    _answers_as_python(source, {"n": "int64"}, "repeated_owned_list_reads", tmp_path)


def test_identity_return_keeps_the_callers_keyed_field(tmp_path):
    from src.compiler.concordance_declarations import (
        FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS, SOURCE_CALL_RETURN_ALIAS, SOURCE_SPAN,
    )

    module = _answers_as_python('''
from dataclasses import dataclass

@dataclass
class Mix:
    kg: dict[int, int]

def root(a: int, b: int) -> int:
    mix = Mix({1: a})
    before = keep(mix).kg[1]
    alias = keep(m=mix)
    alias.kg = {1: b}
    return before * 100 + mix.kg[1] * 10 + alias.kg[1]

def keep(m: Mix) -> Mix:
    return m
''', {"a": "int64", "b": "int64"}, "row_keyed_identity_return", tmp_path)
    book = module.metadata["identity_book"]
    page = book.page(SOURCE_CALL_RETURN_ALIAS)
    rows = tuple(page.rows())
    assert len(rows) == 2
    assert page.latest(rows[0]) == page.latest(rows[1])
    for row in rows:
        receipt = book.latest_ref(SOURCE_CALL_RETURN_ALIAS, row)
        assert {source.page for source, _stage in book.edges_into(receipt)} >= {
            FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS, SOURCE_SPAN,
        }


def test_effectful_return_is_not_replaced_with_its_actual():
    source = '''
from dataclasses import dataclass

@dataclass
class Mix:
    kg: dict[int, int]

def reset(m: Mix) -> Mix:
    m.kg = {1: 99}
    return m

def root(value: int) -> int:
    mix = Mix({1: value})
    return reset(mix).kg[1]
'''
    with pytest.raises(ValueError, match="returned_collection_read"):
        lower_ast_source_to_ssa(
            source, "root", name="row_effectful_keyed_return", extraction_contract=str(CONTRACT),
            progress=lambda _message: None, progress_bars=False,
        )


@pytest.mark.parametrize("store_key", ["key", "key + 1"])
def test_conditional_keyed_return_records_the_source_location(store_key):
    from src.compiler.concordance_declarations import (
        CLASS_FIELD_DECLARATION, FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS,
        SOURCE_CALL_KEYED_RETURN_LOCATION, SOURCE_SPAN,
    )
    from src.compiler.identity_concordance import IdentityBook

    source = '''
from dataclasses import dataclass

@dataclass
class Mix:
    kg: dict[int, int]

@dataclass
class Field:
    mix: dict[int, Mix]

def contents(owner: Field, key: int, value: int) -> Mix:
    item = owner.mix.get(key)
    if item is None:
        amount = value + 10
        item = Mix({1: amount})
        owner.mix[STORE_KEY] = item
    return item

def root(key: int, value: int) -> int:
    owner = Field({4: Mix({1: 0})})
    item = contents(owner, key, value)
    return item.kg.get(1, 0)
'''.replace("STORE_KEY", store_key)
    book = IdentityBook()
    detail = ": keyed_return_storage" if store_key == "key" else ""
    with pytest.raises(ValueError, match=rf"\(returned_collection_read{detail}\)"):
        lower_ast_source_to_ssa(
            source, "root", name="row_conditional_keyed_return",
            extraction_contract=str(CONTRACT), identity_book=book,
            progress=lambda _message: None, progress_bars=False,
        )
    namespace = {"__name__": "row_conditional_keyed_return"}
    exec(source, namespace)
    assert namespace["root"](4, 2) == 0
    assert namespace["root"](5, 2) == 12

    page = book.page(SOURCE_CALL_KEYED_RETURN_LOCATION)
    if store_key != "key":
        assert not tuple(page.rows())
        return
    row, = page.rows()
    owner, field, key, declaration = page.latest(row)
    assert field == "mix" and owner != key
    assert declaration.row[1:] == ("Field", "mix")
    receipt = book.latest_ref(SOURCE_CALL_KEYED_RETURN_LOCATION, row)
    assert {source.page for source, _stage in book.edges_into(receipt)} >= {
        CLASS_FIELD_DECLARATION, FUNCTION_ADDRESS, PROCESS_GRAPH_OPERANDS, SOURCE_SPAN,
    }


@pytest.mark.parametrize("body", [
    "    m = Lot(a, b)\n    return len(m.parts) * 100 + m.n + m.k\n",
    # The object may be kept and read beside the collection.
    "    m = made(a)\n    q = made(b)\n    return (m.n * 10 + q.k) * 10 + q.n\n",
], ids=["built_here", "numbers_beside"])
def test_object_with_a_bare_list(body, tmp_path):
    _answers_as_python(
        LOT.replace("KIND", "list").replace("MAKE", "list").replace(
            "ROWS", "[v, 2, 7]",
        ) + "def root(a: int, b: int) -> int:\n" + body,
        {"a": "int64", "b": "int64"}, "row_bare_list", tmp_path)


@pytest.mark.parametrize("source, reason", [
    # Wrong 12 of 16 since 618cfe89a: two parameters, one object.
    ("def two(q: Acc, r: Acc, v: int) -> int:\n    n = q.total\n"
     "    add(r, v)\n    return q.total * 10 + n\n"
     "def root(a: int, b: int) -> int:\n    q = Acc(a)\n"
     "    return two(q, q, b)\n", "object_given_twice"),
    # Wrong 8 of 16 at 76b49f39d: the read's place is in another block.
    ("def wr(q: Acc, v: int) -> int:\n    n = q.total\n    if v > 0:\n"
     "        add(q, v)\n    return q.total * 10 + n\n"
     "def root(a: int, b: int) -> int:\n    q = Acc(a)\n"
     "    return wr(q, b)\n", "field_reload_across_blocks"),
    # Wrong 12 and 16 of 16: the write had no destination.
    ("from dataclasses import dataclass\n@dataclass\nclass Mix:\n"
     "    acc: Acc\n    k: int\ndef mix(v: int) -> Mix:\n"
     "    return Mix(Acc(v), v + 1)\ndef root(a: int, b: int) -> int:\n"
     "    p = mix(a)\n    p.k = p.k + b\n    return p.k\n",
     "returned_object_write"),
    ("def mine(v: int):\n    p = Acc(v)\n    return p\n"
     "def root(a: int, b: int) -> int:\n    p = mine(a)\n"
     "    p.total = b\n    return p.total\n", "returned_object_write"),
], ids=["one_object_twice", "store_in_one_arm", "write_without_storage",
        "write_to_unknown_class"])
def test_unordered_read_is_refused_not_misread(source, reason):
    with pytest.raises(ValueError, match=reason):
        lower_ast_source_to_ssa(
            ACCOUNT + source, "root", name="row_unordered",
            extraction_contract=str(CONTRACT),
            progress=lambda _message: None)


def test_store_through_an_unannotated_parameter_stays_refused():
    # ``put`` has no class for ``record`` and its store is dropped; with
    # slots the read answered the construction's value (12 of 16 wrong).
    with pytest.raises(ValueError, match="record_stored_by_call"):
        lower_ast_source_to_ssa(ACCOUNT + '''
def put(record, v):
    record.total = record.total + v
def root(a: int, b: int) -> int:
    acc = Acc(a)
    put(acc, b)
    return acc.total * 100 + a
''', "root", name="row_unannotated", extraction_contract=str(CONTRACT),
            progress=lambda _message: None)


def test_dataclass_without_a_written_constructor_stays_refused():
    # ``__post_init__`` is not carried: the class keeps no slots, so the read
    # after the storing call is refused by name, never answered.
    with pytest.raises(ValueError, match="record_stored_by_call"):
        lower_ast_source_to_ssa('''
from dataclasses import dataclass
@dataclass
class Acc:
    total: int
    def __post_init__(self):
        self.total = self.total * 2
def add(acc: Acc, v: int) -> int:
    acc.total = acc.total + v
    return acc.total
def root(a: int, b: int) -> int:
    acc = Acc(a)
    add(acc, b)
    return acc.total
''', "root", name="row_post_init", extraction_contract=str(CONTRACT),
            progress=lambda _message: None)
