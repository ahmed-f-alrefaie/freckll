"""Solves the linear systems of the Rosenbrock method."""

import numba as nb
import numpy as np
from scipy import sparse
from scipy.linalg import lapack
from scipy.sparse import linalg as spla

from ..types import FreckllArray, FreckllArrayInt


@nb.njit(nogil=True)
def _extract_layers(
    data: FreckllArray, indices: FreckllArrayInt, indptr: FreckllArrayInt, scale: float, num_species: int
) -> tuple[bool, FreckllArray, FreckllArray, FreckllArray]:
    """Split ``I - scale * J`` in a dense block per layer and the coupling to the layers before and after.

    The first value is False if J has any other elements.
    """
    num_layers = (indptr.size - 1) // num_species
    blocks = np.zeros((num_layers, num_species, num_species))
    before = np.zeros((num_layers, num_species))
    after = np.zeros((num_layers, num_species))

    for col in range(indptr.size - 1):
        layer, species = divmod(col, num_species)
        blocks[layer, species, species] += 1.0
        for i in range(indptr[col], indptr[col + 1]):
            row_layer, row_species = divmod(indices[i], num_species)
            value = -scale * data[i]
            if row_layer == layer:
                blocks[layer, row_species, species] += value
            elif value == 0.0:
                continue
            elif row_species != species:
                return False, blocks, before, after
            elif row_layer == layer + 1:
                before[row_layer, species] += value
            elif row_layer == layer - 1:
                after[row_layer, species] += value
            else:
                return False, blocks, before, after
    return True, blocks, before, after


class StepMatrix:
    r"""The matrix $I - \gamma h J$ of a step.

    Reactions couple the species in a layer, and transport couples a species to itself in the
    neighbouring layers. Eliminating one layer after the other only needs small dense matrices,
    which is much faster than a general sparse solver. For layer $i$ with block $D_i$ and
    diagonal couplings $B_i$ and $A_i$ to the layers before and after:

    $$
    S_i = D_i - B_i S_{i-1}^{-1} A_{i-1}
    $$

    This cannot swap equations between layers to limit rounding errors like a general solver. Each
    solution is therefore refined, and SuperLU takes over if that does not converge or if the matrix
    has another form.
    """

    # Largest last refinement, compared to the solution and to y
    tolerance = 1e-2
    max_refinements = 3
    # Errors in values of y below this do not matter
    negligible = 1e-15

    def __init__(self, jacobian: sparse.spmatrix, scale: float, num_species: int, y: FreckllArray) -> None:
        r"""Factorise the matrix.

        Args:
            jacobian: The Jacobian $J$.
            scale: The factor $\gamma h$.
            num_species: The number of species in each layer.
            y: The current solution, which sets the accuracy that is needed.

        Raises:
            RuntimeError: If the matrix is singular.

        """
        self.jacobian = jacobian.tocsc()
        self.scale = scale
        self.weight = scale / (np.abs(y) + self.negligible)
        self.superlu = None
        if not self._eliminate_layers(num_species):
            self._use_superlu()

    def _eliminate_layers(self, num_species: int) -> bool:
        j = self.jacobian
        layered, blocks, self.before, self.after = _extract_layers(j.data, j.indices, j.indptr, self.scale, num_species)
        if not layered:
            return False

        self.inverses = np.empty_like(blocks)
        for i, block in enumerate(blocks):
            if i > 0:
                block -= self.before[i][:, None] * self.inverses[i - 1] * self.after[i - 1]
            lu, pivots, singular = lapack.dgetrf(block)
            if singular:
                return False
            self.inverses[i] = lapack.dgetri(lu, pivots)[0]
        return bool(np.all(np.isfinite(self.inverses[-1])))

    def _use_superlu(self) -> None:
        matrix = sparse.eye(self.jacobian.shape[0], format="csc") - self.scale * self.jacobian
        # Layers only couple to their neighbours, so the natural order has the least fill-in
        self.superlu = spla.splu(matrix, permc_spec="NATURAL")

    def _solve_layers(self, rhs: FreckllArray) -> FreckllArray:
        x = rhs.reshape(self.before.shape).copy()
        x[0] = self.inverses[0] @ x[0]
        for i in range(1, len(x)):
            x[i] = self.inverses[i] @ (x[i] - self.before[i] * x[i - 1])
        for i in range(len(x) - 2, -1, -1):
            x[i] -= self.inverses[i] @ (self.after[i] * x[i + 1])
        return x.ravel()

    def _residual(self, x: FreckllArray, rhs: FreckllArray) -> FreckllArray:
        return rhs - x + self.scale * (self.jacobian @ x)

    def solve(self, rhs: FreckllArray) -> FreckllArray:
        """Solve for the given right hand side.

        The solution is refined at least once, as rounding errors in large steps otherwise cause
        needless rejections. It is NaN if the matrix turns out to be singular.
        """
        if self.superlu is None:
            x = self._solve_layers(rhs)
            for _ in range(self.max_refinements):
                correction = self._solve_layers(self._residual(x, rhs))
                x = x + correction
                size = np.max(self.weight * np.abs(x))
                # False for NaN
                if np.max(self.weight * np.abs(correction)) <= self.tolerance * min(1.0, size):
                    return x
            try:
                self._use_superlu()
            except RuntimeError:
                return np.full_like(rhs, np.nan)

        x = self.superlu.solve(rhs)
        return x + self.superlu.solve(self._residual(x, rhs))
