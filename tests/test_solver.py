"""Test solver wrappers and transforms."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from scipy import sparse

from freckll.io.dispatcher import dispatch_solver
from freckll.kinetics import AltitudeSolveError
from freckll.solver import BDF, LSODA, Rosenbrock
from freckll.solver.solver import Solver, remember_last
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


def _decay(rtol, f=None, **kwargs):
    """Integrate an abundant and a trace species that both decay, with a known solution."""
    rates = np.array([0.1, 3.0])
    y0 = np.array([1.0, 1e-8])
    result = Rosenbrock(None)._run_solver(
        f or (lambda t, y: -rates * y),
        lambda t, y: sparse.diags(-rates, format="csc"),
        y0,
        0.0,
        1.0,
        num_species=2,
        transform=UnityTransform(),
        rtol=rtol,
        atol=1e-20,
        maxiter=10000,
        **kwargs,
    )
    assert result["success"]
    assert result["times"][-1] == 1.0
    return result, np.abs(result["y"][-1] / (y0 * np.exp(-rates)) - 1)


def test_rosenbrock_rtol_is_relative():
    """rtol controls the accuracy of a trace species too. It is per step, so errors add up a little."""
    _, loose = _decay(1e-2)
    _, tight = _decay(1e-4)
    assert loose.max() < 5e-2
    assert tight.max() < 5e-4


def test_rosenbrock_rejects_inaccurate_steps():
    """A first step that is far too large is retried instead of accepted."""
    result, error = _decay(1e-3, initial_step=1.0)
    assert len(result["times"]) > 2
    assert error.max() < 5e-3


def test_rosenbrock_dilution_by_unsettled_reactions():
    """Fast reactions that are slightly off balance must not change an inert species in a long step."""
    balance = 1e10
    # A <-> 2B, and an inert species
    change = np.array([-1.0, 2.0, 0.0])

    def reaction(y):
        return balance * (y[0] - y[1] ** 2)

    def dilution_rate(y):
        return np.full(3, change.sum() * reaction(y) / y.sum())

    def f(t, y):
        return change * reaction(y) - y * dilution_rate(y)

    def jac(t, y):
        d_reaction = balance * np.array([1.0, -2 * y[1], 0.0])
        d_rate = change.sum() * d_reaction / y.sum()
        return sparse.csc_matrix(np.outer(change, d_reaction) - np.outer(y, d_rate))

    # Balanced, apart from one part in a million
    y0 = np.array([0.25, 0.5 * (1 + 1e-6), 1e-5])
    result = Rosenbrock(None)._run_solver(
        f, jac, y0, 0.0, 1e7, 3, UnityTransform(), initial_step=1e5, dilution_rate=dilution_rate, maxiter=50
    )

    assert result["success"]
    y = result["y"][-1]
    np.testing.assert_allclose(y.sum(), y0.sum(), rtol=1e-6)
    # Relative to the atoms in A and B, which reactions conserve
    np.testing.assert_allclose(y[2] / (2 * y[0] + y[1]), y0[2] / (2 * y0[0] + y0[1]), rtol=1e-4)


def test_rosenbrock_rejects_failed_altitude():
    """A step to a state without a valid altitude is retried."""
    calls = []

    def f(t, y):
        calls.append(y)
        # The third call evaluates the new state of the first step
        if len(calls) == 3:
            raise AltitudeSolveError
        return -np.array([0.1, 3.0]) * y

    _, error = _decay(1e-3, f=f)
    assert error.max() < 5e-3


def test_rosenbrock_times_match_solution_when_stopped():
    """Stopping early must not store more solutions than times."""
    result = Rosenbrock(None)._run_solver(
        lambda t, y: -y,
        lambda t, y: sparse.diags(-np.ones(2), format="csc"),
        np.ones(2),
        0.0,
        1.0,
        num_species=2,
        transform=UnityTransform(),
        maxiter=3,
    )
    assert not result["success"]
    assert len(result["times"]) == len(result["y"])


@pytest.mark.parametrize("solver", [Rosenbrock, BDF])
def test_solver_specific_default_tolerances(solver, monkeypatch):
    received = {}

    def record(self, f, jac, y0, t0, t1, num_species, **kwargs):
        received.update(kwargs)
        return {"num_jac_evals": 0, "num_dndt_evals": 0, "success": True, "times": [t0], "y": [y0]}

    monkeypatch.setattr(solver, "_run_solver", record)
    instance = solver(SimpleNamespace(masses=np.ones(2) * u.u, species=["H2", "He"]))
    instance.temperature = np.full(3, 1000.0) * u.K
    instance.pressure = np.ones(3) * u.bar
    instance.solve(np.full((2, 3), 0.5), (0.0, 1.0))
    assert (received["atol"], received["rtol"]) == (solver.default_atol, solver.default_rtol)


@pytest.mark.parametrize("name", ["log", "log10", "logit"])
def test_nonlinear_transforms_are_ignored_with_a_warning(name, monkeypatch, caplog):
    """Input files may ask for these, but long runs only converge in normal variables."""
    received = {}

    def record(self, f, jac, y0, t0, t1, num_species, **kwargs):
        received.update(kwargs, f=f, jac=jac)
        return {"num_jac_evals": 0, "num_dndt_evals": 0, "success": True, "times": [t0], "y": [y0]}

    monkeypatch.setattr(Rosenbrock, "_run_solver", record)
    network = SimpleNamespace(masses=np.ones(2) * u.u, species=["H2", "He"])
    solver, kwargs = dispatch_solver({"transform": name}, network)
    solver.temperature = np.full(3, 1000.0) * u.K
    solver.pressure = np.ones(3) * u.bar

    with caplog.at_level("WARNING", logger="freckll"):
        solver.solve(np.full((2, 3), 0.5), (0.0, 1.0), **kwargs)

    assert "is ignored" in caplog.text
    used = [received["transform"], received["f"].keywords["transform"], received["jac"].keywords["transform"]]
    assert all(isinstance(transform, UnityTransform) for transform in used)


def test_remember_last_only_reuses_the_same_state():
    """A solver that overwrites its array in place must not get the old result back."""
    calls = []

    def total(array):
        calls.append(array.copy())
        return array.sum()

    evaluate = remember_last(total)
    y = np.array([1.0, 2.0])
    assert evaluate(y) == evaluate(y.copy()) == 3.0
    assert len(calls) == 1

    y[0] = 5.0
    assert evaluate(y) == 7.0
    assert len(calls) == 2


def test_rosenbrock_reuses_evaluations():
    """Each try needs two new rates of change, and a rejected step keeps its Jacobian."""
    rates = np.array([0.1, 3.0])
    calls = {"f": 0, "jac": []}

    def f(t, y):
        calls["f"] += 1
        return -rates * y

    def jac(t, y):
        calls["jac"].append(y.copy())
        return sparse.diags(-rates, format="csc")

    # The first step is far too large, so some are rejected
    result = Rosenbrock(None)._run_solver(
        f, jac, np.ones(2), 0.0, 1.0, 2, UnityTransform(), rtol=1e-3, atol=1e-20, initial_step=1.0
    )

    assert result["success"]
    assert len(np.unique(calls["jac"], axis=0)) == len(calls["jac"])
    tries = (calls["f"] - 1) / 2
    assert tries > len(calls["jac"])
    assert (result["num_dndt_evals"], result["num_jac_evals"]) == (calls["f"], len(calls["jac"]))
