"""A method called on a fresh construction of a submitted-text class is pursued.

Program (issue 6e4e2fcb): ``return A().load('x.bin')`` where ``A`` is a class
defined in the submitted text and ``load`` opens a ``with open(...)`` scope
around ``pickle.load``.  The receiver of ``.load`` is a ``Call``, not a name,
so pursuit resolved the method to None and logged

    [ast-parent] unresolved call 'load' ... reason=dynamic_or_primitive

``A.load`` was never pursued, its ``open``/``pickle.load`` calls carried no
extraction receipt, the pickle payload lowerer left the ``with`` in place, and
deployment refused with MissingResourceControlTopology ("native resource
scope requires concorded entry, exit and cleanup edges").

Rule: a construction of a submitted-text class has that class's source
identity -- the same identity ``self`` carries inside its methods -- so the
``.`` step resolves the method exactly as ``self.load()`` does.  The control,
the same scope reached through a free function, already lowered.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

SHEET = Path(__file__).resolve().parents[1] / "extraction_contracts" / "program_extraction.yaml"

FRESH_CONSTRUCTION = """
import pickle

class A:
    def load(self, path):
        with open(path, 'rb') as handle:
            return pickle.load(handle)

def root():
    return A().load('x.bin')
"""

FRESH_CONSTRUCTION_FIELD = """
class A:
    def __init__(self, n):
        self.n = n

    def get(self):
        return self.n + 1

def root():
    return A(3).get()
"""


def _lower(source):
    return lower_ast_source_to_ssa(
        source,
        "root",
        name="w_fresh_construction",
        extraction_contract=ExtractionContract(SHEET),
        progress_bars=False,
    )


def test_method_on_fresh_construction_is_pursued_and_its_with_scope_lowers(capsys):
    _lower(FRESH_CONSTRUCTION)
    log = capsys.readouterr()
    text = log.out + log.err
    assert "unresolved call 'load' line=10 reason=dynamic_or_primitive" not in text
    # The method body was reached: its open/pickle.load calls are now seen
    # (and reported at the extraction contract's boundary), not skipped.
    assert "unresolved call 'open' line=6 reason=declared_boundary" in text


def test_method_on_fresh_construction_reads_constructor_field(capsys, tmp_path):
    import numpy as np
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    module, _, exports = _lower(FRESH_CONSTRUCTION_FIELD)
    log = capsys.readouterr()
    assert "unresolved call 'get'" not in log.out + log.err
    # Positive check: the compiled program reads the initialized n slot and
    # adds one.  This catches a pursuit that resolves get on the wrong
    # receiver record.
    root = module.functions[exports[0]]
    outputs = [int(value.id) for block in root.blocks.values() for ins in block.instrs
               if ins.op == "Ret" for value in ins.args]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path)
    execution = artifact.prepare_execution({}).run()
    assert int(np.asarray(execution.buffers[outputs[0]]).reshape(-1)[0]) == 4


FRESH_CONSTRUCTION_PARAMETER_FIELD = """
class A:
    def __init__(self, n):
        self.n = n

    def get(self):
        return self.n + 1

def root(n: int):
    return A(n).get()
"""


def test_method_reads_constructor_field_set_from_unannotated_parameter(capsys, tmp_path):
    """Issue 0aa576d3: ``self.n = n`` with an unannotated ``n``.

    The constructor actual specializes ``n`` to ``builtins.int``.  That class
    was read as a nested record, so root's construction record held ``A.n``
    as an empty RECORD field and the call to ``get`` was refused ("scalar
    field 'A.n' of caller record 2 has input slots []").  ``get``'s Add also
    had no settled dtype, since the field had no scalar receipt.
    """

    import numpy as np
    from src.compiler.ssa_c_backend import emit_ssa_to_c

    module, _, exports = _lower(FRESH_CONSTRUCTION_PARAMETER_FIELD)
    capsys.readouterr()
    root = module.functions[exports[0]]
    outputs = [int(value.id) for block in root.blocks.values() for ins in block.instrs
               if ins.op == "Ret" for value in ins.args]
    artifact = emit_ssa_to_c(module, exports[0])
    assert artifact.complete, artifact.shortfalls
    artifact.compile(tmp_path)
    formal = [int(value.id) for value in root.args
              if int(value.id) not in set(artifact.private_root_formals)]
    assert len(formal) == 1, formal
    execution = artifact.prepare_execution({formal[0]: np.asarray(41, dtype=np.int64)}).run()
    assert int(np.asarray(execution.buffers[outputs[0]]).reshape(-1)[0]) == 42
