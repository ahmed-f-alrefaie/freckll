"""Solves the linear systems of the Rosenbrock method."""

from typing import NamedTuple, Optional

import numba as nb
import numpy as np
from scipy import sparse
from scipy.linalg import lapack, qr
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


def _layer_sums(weights: FreckllArray, values: FreckllArray) -> FreckllArray:
    return np.einsum("lks,ls->lk", weights, values)


class ConservedSums(NamedTuple):
    """Sums over the species of a layer that only transport can change, such as the atoms of an element."""

    # Weight of each species in each sum, for each layer
    weights: FreckllArray
    # Derivative of the transport of each species by its own abundance, for each layer
    transport: FreckllArray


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

    Reactions are so fast in hot layers that rounding errors in $h J$ are larger than the identity.
    The step then creates or destroys atoms. One equation per conserved sum is therefore replaced by
    that sum of all equations, in which the reactions cancel exactly.
    """

    # Largest last refinement, compared to the solution and to y
    tolerance = 1e-2
    max_refinements = 3
    # Errors in values of y below this do not matter
    negligible = 1e-15

    def __init__(
        self,
        jacobian: sparse.spmatrix,
        scale: float,
        num_species: int,
        y: FreckllArray,
        conserved: Optional[ConservedSums] = None,
    ) -> None:
        r"""Factorise the matrix.

        Args:
            jacobian: The Jacobian $J$.
            scale: The factor $\gamma h$.
            num_species: The number of species in each layer.
            y: The current solution, which sets the accuracy that is needed.
            conserved: The sums that reactions do not change. SuperLU does not use them.

        Raises:
            RuntimeError: If the matrix is singular.

        """
        self.jacobian = jacobian.tocsc()
        self.scale = scale
        self.weight = scale / (np.abs(y.reshape(-1, num_species)) + self.negligible)
        self.superlu = None

        layers = y.reshape(-1, num_species)
        # Values below this are treated as equally small
        self.size = np.maximum(np.abs(layers), 1e-30)
        if conserved is None:
            self.transport = np.zeros_like(layers)
            self.sums = self.transported = np.zeros((len(layers), 0, num_species))
        else:
            # The last one is the sum of the VMR, which is fixed and so does not change by transport either
            total = np.ones((len(layers), 1, num_species))
            self.transport = conserved.transport
            self.sums = np.concatenate((conserved.weights, total), axis=1)
            self.transported = np.concatenate((conserved.weights, 0 * total), axis=1)
        # Replace the equations of the species that hold most of each sum
        num_sums = self.sums.shape[1]
        self.replaced = np.array([
            qr(sums * size, mode="r", pivoting=True)[1][:num_sums] for sums, size in zip(self.sums, self.size)
        ])
        if not self._eliminate_layers(num_species):
            self._use_superlu()

    def _eliminate_layers(self, num_species: int) -> bool:
        j = self.jacobian
        layered, blocks, self.before, self.after = _extract_layers(j.data, j.indices, j.indptr, self.scale, num_species)
        if not layered:
            return False

        # The inverses are for a right hand side in which the equations are already replaced
        self.inverses = np.empty_like(blocks)
        self.full_inverses = np.empty_like(blocks)
        sums = self.sums - self.transported * (self.scale * self.transport)[:, None, :]
        for i, block in enumerate(blocks):
            if i > 0:
                coupling = self.before[i][:, None] * self.full_inverses[i - 1] * self.after[i - 1]
                block -= coupling
                sums[i] -= self.transported[i] @ coupling
            replaced = self.replaced[i]
            block[replaced] = sums[i]

            # Scale to abundances and equations of similar size, which limits rounding errors
            block *= self.size[i]
            largest = np.abs(block).max(axis=1)
            # Also false for NaN
            if not np.all(largest > 0):
                return False
            row_scale = 1 / largest
            lu, pivots, singular = lapack.dgetrf(block * row_scale[:, None])
            if singular:
                return False
            self.inverses[i] = self.size[i][:, None] * lapack.dgetri(lu, pivots)[0] * row_scale

            self.full_inverses[i] = self.inverses[i]
            self.full_inverses[i][:, replaced] = 0
            self.full_inverses[i] += self.inverses[i][:, replaced] @ self.transported[i]
        return bool(np.all(np.isfinite(self.inverses[-1])))

    def _use_superlu(self) -> None:
        matrix = sparse.eye(self.jacobian.shape[0], format="csc") - self.scale * self.jacobian
        # Layers only couple to their neighbours, so the natural order has the least fill-in
        self.superlu = spla.splu(matrix, permc_spec="NATURAL")

    def _solve_layers(self, rhs: FreckllArray, sums: FreckllArray) -> FreckllArray:
        """Solve for a right hand side and its sums, which go in the replaced equations."""
        rhs = rhs.reshape(self.before.shape).copy()
        np.put_along_axis(rhs, self.replaced, sums, axis=1)

        x = np.empty_like(rhs)
        x[0] = self.inverses[0] @ rhs[0]
        for i in range(1, len(x)):
            x[i] = self.inverses[i] @ rhs[i] - self.full_inverses[i] @ (self.before[i] * x[i - 1])
        for i in range(len(x) - 2, -1, -1):
            x[i] -= self.full_inverses[i] @ (self.after[i] * x[i + 1])
        return x

    def _residual(self, x: FreckllArray, rhs: FreckllArray) -> FreckllArray:
        return rhs - x + self.scale * (self.jacobian @ x)

    def _residual_sums(self, x: FreckllArray, rhs_sums: FreckllArray) -> FreckllArray:
        """Sums of the residual, without the reactions as they cancel."""
        transport = self.scale * self.transport * x
        transport[1:] -= self.before[1:] * x[:-1]
        transport[:-1] -= self.after[:-1] * x[1:]
        return rhs_sums - _layer_sums(self.sums, x) + _layer_sums(self.transported, transport)

    def solve(self, rhs: FreckllArray, rhs_without_reactions: Optional[FreckllArray] = None) -> FreckllArray:
        """Solve for the given right hand side.

        The solution is refined at least once, as rounding errors in large steps otherwise cause
        needless rejections. It is NaN if the matrix turns out to be singular.

        Args:
            rhs: The right hand side.
            rhs_without_reactions: The same without the contribution of reactions and dilution. Its
                conserved sums are more accurate, as these cancel. If None, rhs is used.
        """
        if self.superlu is None:
            without = rhs if rhs_without_reactions is None else rhs_without_reactions
            sums = _layer_sums(self.transported, without.reshape(self.before.shape))
            x = self._solve_layers(rhs, sums)
            for _ in range(self.max_refinements):
                correction = self._solve_layers(self._residual(x.ravel(), rhs), self._residual_sums(x, sums))
                x = x + correction
                size = np.max(self.weight * np.abs(x))
                # False for NaN
                if np.max(self.weight * np.abs(correction)) <= self.tolerance * min(1.0, size):
                    return x.ravel()
            try:
                self._use_superlu()
            except RuntimeError:
                return np.full_like(rhs, np.nan)

        x = self.superlu.solve(rhs)
        return x + self.superlu.solve(self._residual(x, rhs))
