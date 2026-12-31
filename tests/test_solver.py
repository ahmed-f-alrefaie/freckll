"""Test solver wrappers and transforms."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from scipy import sparse

from freckll.solver import BDF, LSODA
from freckll.solver.solver import Solver
from freckll.solver.transform import Log10Transform, LogitTransform, LogTransform, UnityTransform


@pytest.mark.parametrize("transform", [UnityTransform(), LogTransform(), Log10Transform(), LogitTransform()])
def test_transform_jacobian(transform):
    """The transformed Jacobian matches finite differences of the transformed ODE."""
    y = np.array([0.2, 0.03, 0.5])
    coupling = np.array([[-3.0, 1.0, 0.0], [2.0, -1.0, 0.5], [0.0, 4.0, -2.0]])

    def rhs(x):
        y = transform.inverse_transform(x)
        return transform.derivative(y) * (coupling @ y**2)

    x = transform.transform(y)
    step = 1e-6
    expected = np.column_stack([(rhs(x + dx) - rhs(x - dx)) / (2 * step) for dx in step * np.eye(3)])

    jac = transform.transform_jacobian(sparse.csc_matrix(coupling * 2 * y), y, coupling @ y**2)

    np.testing.assert_allclose(jac.toarray(), expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("solver", [BDF, LSODA])
def test_scipy_solver_output_is_time_first(solver):
    """Each entry of the solution is the full state at one time."""
    rates = np.linspace(0.1, 1.0, 12)
    y0 = np.linspace(1.0, 2.0, 12)

    result = solver(None)._run_solver(
        lambda t, y: -rates * y,
        lambda t, y: sparse.diags(-rates, format="csc"),
        y0,
        0.0,
        1.0,
        num_species=2,
        transform=UnityTransform(),
        rtol=1e-6,
        atol=1e-10,
    )

    assert result["success"]
    expected = y0 * np.exp(-rates * np.asarray(result["times"])[:, None])
    np.testing.assert_allclose(result["y"], expected, rtol=1e-4)


@pytest.mark.parametrize("names", [("dn_crit", "dndt_crit"), ("df_criteria", "dfdt_criteria")])
def test_convergence_settings_reach_solver(names):
    """Both spellings of the convergence criteria are honoured."""
    received = {}

    class RecordingSolver(Solver):
        def _run_solver(self, f, jac, y0, t0, t1, num_species, **kwargs):
            received.update(kwargs)
            return {"num_jac_evals": 0, "num_dndt_evals": 0, "success": True, "times": [t0], "y": [y0]}

    solver = RecordingSolver(SimpleNamespace(masses=np.ones(2) * u.u, species=["H2", "He"]))
    solver.temperature = np.full(3, 1000.0) * u.K
    solver.pressure = np.ones(3) * u.bar

    solver.solve(np.full((2, 3), 0.5), (0.0, 1.0), **dict(zip(names, (0.25, 0.125))))

    assert received["df_criteria"] == 0.25
    assert received["dfdt_criteria"] == 0.125
