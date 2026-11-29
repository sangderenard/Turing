from src.common.tensors.compression import octet_lz
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.project_compilation_product import (
    DEFAULT_PROJECT_EXTRACTION_CONTRACT,
)

def test_bytes_copies_retain_octet_descriptor_through_concat_and_call():
    source = (
        "def head_of(octets):\n"
        "    return _int(octets[1:][0])\n\n\n"
        "def root(data: bytes, dictionary: bytes):\n"
        "    data, dictionary = bytes(data), bytes(dictionary)\n"
        "    octets = _tensor(dictionary + data)\n"
        "    return head_of(octets)\n"
    )
    module, _, _ = lower_ast_source_to_ssa(
        source, "root",
        python_bindings={"_tensor": octet_lz._tensor, "_int": octet_lz._int},
        extraction_contract=DEFAULT_PROJECT_EXTRACTION_CONTRACT,
        name="bytes_rebind",
    )
    receivers = [
        function.args[0]
        for name, function in module.functions.items()
        if "___int__specialized" in name and "planned_region" not in name
    ]
    assert receivers
    assert all(str(arg.dtype) == "int64" for arg in receivers)
