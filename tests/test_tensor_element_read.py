"""``call(...)[k]`` and ``t[1:][k]``: element reads versus tuple projections.

One lowering of the real ``octet_lz`` helpers through the public entry:

* ``tensor_fn(data)[0]`` -- the callee returns ONE tensor, so ``[0]`` is an
  element read: it drops one axis and keeps the element dtype, and a region
  computes it (``_call_returns_one_value``);
* ``first, second = pair_fn(data)`` -- the callee returns a named tuple
  ``pair``, so its members are projections with ``left``'s and ``right``'s
  full rank and dtype (the control: were they taken for element reads,
  ``first[0]`` below would index a scalar).  A caller reading only
  ``pair_fn(data)[0]`` is refused by the frame linker on main as well
  ("linked callee lost an authored output"), a separate stop;
* ``_tensor(data)[1:][0]`` -- a literal index of a slice.

Each read reaches ``_int``, whose ``value.item()`` needs an int64 receiver;
before the fix the first and third were refused ("region value 2 (item in
function '_int') has no settled dtype") or minted a root formal for the read.
"""

from src.common.tensors.compression import octet_lz
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.project_compilation_product import (
    DEFAULT_PROJECT_EXTRACTION_CONTRACT,
)

SOURCE = (
    "def tensor_fn(data):\n"
    "    return _tensor(data)\n"
    "\n\n"
    "def pair_fn(data):\n"
    "    left = _tensor(data)\n"
    "    right = left * 2\n"
    "    pair = (left, right)\n"
    "    return pair\n"
    "\n\n"
    "def root(data: bytes):\n"
    "    element = _int(tensor_fn(data)[0])\n"
    "    first, second = pair_fn(data)\n"
    "    member = _int(first[0]) + _int(second[0])\n"
    "    chained = _int(_tensor(data)[1:][0])\n"
    "    return element + member + chained\n"
)


def test_literal_index_reads_element_of_one_tensor_and_member_of_a_tuple():
    module, _outputs, _exports = lower_ast_source_to_ssa(
        SOURCE, "root",
        python_bindings={"_tensor": octet_lz._tensor, "_int": octet_lz._int},
        extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        name="tensor_element_read",
    )

    root = module.functions["tensor_element_read__root"]
    # No read was left without a producer and minted as a root formal.
    assert not [
        argument.id for argument in root.args
        if (argument.accounting or {}).get("source_execution_receipt")
    ]
    receivers = [
        function.args[0]
        for name, function in module.functions.items()
        if "___int__specialized" in name and "planned_region" not in name
    ]
    assert receivers
    assert {str(receiver.dtype) for receiver in receivers} == {"int64"}
