"""A loop that carries array storage unchanged after an earlier loop wrote it.

The nodal solve's Gauss-Jordan step normalizes the pivot row in one loop and
then eliminates below and above it in two more. The last loop carries the
matrix's storage handle unchanged (its Phi takes the same value on entry and
from the latch) and writes through it; that handle was defined in its
preheader, the earlier loop's exit. The final concordance refused this as an
inner generation defined outside the scope, while the identical declaration
on a formal (no defining block) passed. Both must be ruled on alike.
"""
from src.compiler.electrical_llvm import _solve_contract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa

SOURCE = """
def solve(matrix, rhs, current_row, pivot_row_values, current_rhs, pivot_rhs, pivot_rows, pivot_magnitudes):
    for lane in range(1):
        matrix_base = lane * 4 * 4
        vector_base = lane * 4
        for pivot_column in range(4):
            pivot_value = matrix[matrix_base + pivot_column * 4 + pivot_column]
            for normalization_column in range(pivot_column, 4):
                normalization_index = matrix_base + pivot_column * 4 + normalization_column
                matrix[normalization_index] = matrix[normalization_index] / pivot_value
            for elimination_row in range(pivot_column + 1, 4):
                factor = matrix[matrix_base + elimination_row * 4 + pivot_column]
                for elimination_column in range(pivot_column, 4):
                    target_index = matrix_base + elimination_row * 4 + elimination_column
                    source_index = matrix_base + pivot_column * 4 + elimination_column
                    matrix[target_index] = matrix[target_index] - factor * matrix[source_index]
                rhs[vector_base + elimination_row] = rhs[vector_base + elimination_row] - factor * rhs[vector_base + pivot_column]
            for elimination_row in range(4):
                eliminate_above = elimination_row < pivot_column
                factor = matrix[matrix_base + elimination_row * 4 + pivot_column] if eliminate_above else 0.0
                for elimination_column in range(pivot_column, 4):
                    target_index = matrix_base + elimination_row * 4 + elimination_column
                    source_index = matrix_base + pivot_column * 4 + elimination_column
                    matrix[target_index] = matrix[target_index] - factor * matrix[source_index]
                rhs[vector_base + elimination_row] = rhs[vector_base + elimination_row] - factor * rhs[vector_base + pivot_column]
    return rhs
"""


def test_unchanged_storage_carry_defined_in_the_preheader_lowers():
    module, _outputs, _exports = lower_ast_source_to_ssa(
        SOURCE, "solve", name="storage_carry_after_loop",
        extraction_contract=_solve_contract(1, 4),
    )
    assert "storage_carry_after_loop__solve" in module.functions
