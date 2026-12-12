"""build_machine_table's --compile-table refusals, checked before anything compiles (no Nodus tree needed)."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.build_machine_table import compile_rows  # noqa: E402

ROW = {"stage": "gain", "row": {"entry": "gain", "inputs": ["x"], "outputs": ["y"], "lanes": 1}}


class CompileTableRefusals(unittest.TestCase):
    def refuse(self, stages, lookups, message):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, message):
                compile_rows("amp", stages, [], {"x": "float64", "y": "float64"}, {"x": 1, "y": 1}, lookups,
                             Path(folder), Path(folder))

    def test_a_law_stage_is_not_a_row_tool(self):
        self.refuse([ROW, {"stage": "filter", "law": {}}], {}, r"\['filter'\] are not row stages hosted as tools")

    def test_a_row_hosted_as_a_law_row_is_not_a_row_tool(self):
        self.refuse([{**ROW, "host": "law"}], {}, r"\['gain'\] are not row stages hosted as tools")

    def test_lookups_run_between_rows(self):
        self.refuse([ROW], {"wave": {}}, "lookups run between its rows")

    def test_no_stages(self):
        self.refuse([], {}, "are not row stages hosted as tools")


if __name__ == "__main__":
    unittest.main()
