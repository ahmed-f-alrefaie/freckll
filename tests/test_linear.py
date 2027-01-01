"""Test the linear solver of the Rosenbrock method."""

import numpy as np
import pytest
from scipy import sparse

from freckll.solver import Rosenbrock
from freckll.solver.linear import ConservedSums, StepMatrix
from freckll.solver.transform import UnityTransform

LAYERS, SPECIES = 5, 4
SIZE = LAYERS * SPECIES


def _layered_jacobian(rng):
    """Dense within a layer, and each species coupled to itself in the neighbouring layers."""
    blocks = sparse.block_diag([rng.normal(size=(SPECIES, SPECIES)) for _ in range(LAYERS)])
    transport = sparse.diags([rng.normal(size=SIZE - SPECIES) for _ in range(2)], [-SPECIES, SPECIES])
    return (blocks + transport).tocsc()


@pytest.mark.parametrize("scale", [1e-10, 1.0, 1e10])
def test_layers_match_a_dense_solve(scale):
    rng = np.random.default_rng(1)
    jacobian = _layered_jacobian(rng)
    rhs = rng.normal(size=SIZE)

    matrix = StepMatrix(jacobian, scale, SPECIES, np.ones(SIZE))
    x = matrix.solve(rhs)

    assert matrix.superlu is None
    np.testing.assert_allclose(x, np.linalg.solve(np.eye(SIZE) - scale * jacobian.toarray(), rhs), rtol=1e-9)


@pytest.mark.parametrize(
    "element",
    [
        pytest.param((0, SPECIES + 1), id="other species in the next layer"),
        pytest.param((2 * SPECIES, 0), id="two layers apart"),
    ],
)
def test_other_couplings_use_superlu(element):
    rng = np.random.default_rng(2)
    jacobian = _layered_jacobian(rng).tolil()
    jacobian[element] = 3.0
    rhs = rng.normal(size=SIZE)

    matrix = StepMatrix(jacobian, 1.0, SPECIES, np.ones(SIZE))

    assert matrix.superlu is not None
    np.testing.assert_allclose(matrix.solve(rhs), np.linalg.solve(np.eye(SIZE) - jacobian.toarray(), rhs), rtol=1e-9)


@pytest.mark.parametrize("first", [0.0, 1e-15, 1e-12, 1e-6])
def test_layers_that_need_swapping(first):
    """A (nearly) singular first layer is only solvable together with the second one."""
    matrix = np.array([[first, 1.0], [1.0, 1.0]])
    # The values that end up in the matrix after rounding
    jacobian = np.eye(2) - matrix
    matrix = np.eye(2) - jacobian
    rhs = np.array([1.0, 3.0])

    x = StepMatrix(sparse.csc_matrix(jacobian), 1.0, 1, np.ones(2)).solve(rhs)

    np.testing.assert_allclose(x, np.linalg.solve(matrix, rhs), rtol=1e-12)


@pytest.mark.parametrize("wrong", [1e-3, 0.5, np.nan])
def test_inaccurate_layers_fall_back_to_superlu(wrong):
    rng = np.random.default_rng(3)
    jacobian = _layered_jacobian(rng)
    rhs = rng.normal(size=SIZE)
    matrix = StepMatrix(jacobian, 1.0, SPECIES, np.ones(SIZE))
    # Too small by a factor that refinement cannot make up for
    matrix.inverses *= wrong

    x = matrix.solve(rhs)

    assert matrix.superlu is not None
    np.testing.assert_allclose(x, np.linalg.solve(np.eye(SIZE) - jacobian.toarray(), rhs), rtol=1e-9)


def test_singular_step_is_retried():
    """Growth makes I - gamma * h * J singular for one step size, which must not stop the run."""
    gamma = 1 + 1 / np.sqrt(2)
    jacobian = sparse.identity(2, format="csc")
    result = Rosenbrock(None)._run_solver(
        lambda t, y: y,
        lambda t, y: jacobian,
        np.ones(2),
        0.0,
        1.0,
        1,
        UnityTransform(),
        rtol=1e-4,
        initial_step=1 / gamma,
    )
    assert result["success"]
    np.testing.assert_allclose(result["y"][-1], np.e, rtol=1e-3)


def test_fast_reactions_conserve_atoms():
    """Rounding errors of fast reactions exceed the other terms, but must not change the number of atoms."""
    rng = np.random.default_rng(4)
    atoms = np.array([[2.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    y = np.tile([0.5, 0.3, 0.1, 0.1], (LAYERS, 1))
    # Each reaction changes the species along a direction that keeps both elements
    change = np.array([[-1.0, 2.0, 0.0, 0.0], [0.0, 1.0, -1.0, 1.0]])
    assert not np.any(atoms @ change.T)

    blocks = []
    for _ in range(LAYERS):
        reactions = change.T @ (rng.uniform(0.1, 1, (2, 2)) * 1e12 @ -change)
        # Dilution keeps the sum at zero
        blocks.append(reactions - np.outer(y[0], reactions.sum(axis=0)))
    mixing = sparse.diags([np.ones(SIZE - SPECIES)] * 2, [-SPECIES, SPECIES])
    exchange = -np.asarray(mixing.sum(axis=1)).ravel()
    jacobian = (sparse.block_diag(blocks) + mixing + sparse.diags(exchange)).tocsc()

    ratio = (atoms[1] @ y[0]) / (atoms[0] @ y[0])
    weights = np.tile(atoms[1] - ratio * atoms[0], (LAYERS, 1, 1))
    conserved = ConservedSums(weights, exchange.reshape(y.shape))
    rhs = rng.normal(size=y.shape)
    rhs -= y * rhs.sum(axis=1, keepdims=True)

    matrix = StepMatrix(jacobian, 1e6, SPECIES, y.ravel(), conserved)
    x = matrix.solve(rhs.ravel()).reshape(y.shape)

    assert matrix.superlu is None
    # Mixing only moves atoms between layers
    np.testing.assert_allclose(np.sum(x @ weights[0, 0]), np.sum(rhs @ weights[0, 0]), rtol=1e-6)
    np.testing.assert_allclose(x.sum(axis=1), 0.0, atol=1e-12)
