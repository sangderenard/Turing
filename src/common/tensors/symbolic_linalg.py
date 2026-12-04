"""SymPy spellings of AbstractTensor's linear algebra, kept unevaluated.

SymPy, given ``Inverse(A) * b`` of an explicit matrix, expands it at once into
Cramer's rule: determinants in closed form, no pivoting, a size that grows
factorially. A law that needs ``x`` with ``A x = b`` -- a Newton step's
``J dv = -F``, a nodal network's ``Y v = i`` -- states the system instead,
and the compiler lowers it to AbstractTensor's own solver
(``src/common/tensors/linalg.py`` ``solve``: LU with partial pivoting), once
per distinct system, however many of its components the law reads.

    x = linear_solve(A, b)        # an n x 1 ImmutableMatrix of components
    sympy.Eq(v_next, v - x[0])

``LinearSolve`` is the solution vector, ``LinearSolveComponent`` one of its
entries. Neither evaluates: they are declarations
(``bitops.declare`` -> ``Tensor`` with operation ``solve`` /
``solve_component``), lowered by ``symbolic_process_graph``.
"""
from __future__ import annotations

import sympy


class LinearSolve(sympy.Function):
    """The ``x`` with ``A x = b``; arguments ``(n, *A row-major, *b)``."""

    @property
    def size(self) -> int:
        return int(self.args[0])

    @property
    def matrix(self) -> sympy.ImmutableMatrix:
        n = self.size
        return sympy.ImmutableMatrix(n, n, self.args[1:1 + n * n])

    @property
    def rhs(self) -> sympy.ImmutableMatrix:
        n = self.size
        return sympy.ImmutableMatrix(n, 1, self.args[1 + n * n:])


class LinearSolveComponent(sympy.Function):
    """Entry ``index`` of a ``LinearSolve``; arguments ``(solve, index)``."""

    @property
    def solve(self) -> LinearSolve:
        return self.args[0]

    @property
    def index(self) -> int:
        return int(self.args[1])


def linear_solve(matrix, rhs) -> sympy.ImmutableMatrix:
    """The solution of ``matrix * x = rhs`` as a column of declared components."""

    matrix = sympy.ImmutableMatrix(matrix)
    rhs = sympy.ImmutableMatrix(rhs)
    n = matrix.rows
    if matrix.cols != n:
        raise ValueError(f"linear_solve needs a square matrix, got {matrix.shape}")
    if rhs.shape != (n, 1):
        raise ValueError(f"linear_solve needs an {n} x 1 right-hand side, got {rhs.shape}")
    solve = LinearSolve(sympy.Integer(n), *matrix, *rhs)
    return sympy.ImmutableMatrix(n, 1, [LinearSolveComponent(solve, sympy.Integer(i)) for i in range(n)])


__all__ = ["LinearSolve", "LinearSolveComponent", "linear_solve"]
