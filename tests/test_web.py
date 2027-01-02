"""Test the Python side of the "Try FRECKLL" page."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from scipy import sparse

from freckll import distill
from freckll.solver import linear


@pytest.fixture(scope="module")
def web():
    path = Path(__file__).parent.parent / "docs" / "try" / "freckll_web.py"
    spec = importlib.util.spec_from_file_location("freckll_web", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_distill_matches_numba(web):
    values = 10 ** np.random.default_rng(0).uniform(-30, 5, (30, 8))
    np.testing.assert_array_equal(web.distill_array(values.copy()), distill.distill_jit_2d(values.copy()))


def test_compensated_product_matches_numba(web):
    """Also for targets without any terms."""
    rng = np.random.default_rng(0)
    values = 10 ** rng.uniform(-30, 5, (40, 8))
    terms = rng.integers(0, 10, 300), rng.integers(0, 40, 300), rng.choice([-2, -1, 1, 2], 300)
    np.testing.assert_array_equal(
        web.compensated_product(*terms, values, 12), distill.compensated_product(*terms, values, 12)
    )


@pytest.mark.parametrize("coupled_reactions", [False, True])
def test_extract_layers_matches_numba(web, coupled_reactions):
    rng = np.random.default_rng(0)
    matrix = sparse.block_diag([rng.normal(size=(4, 4)) for _ in range(5)]).tolil()
    matrix.setdiag(rng.normal(size=16), 4)
    matrix.setdiag(rng.normal(size=16), -4)
    if coupled_reactions:
        matrix[0, 5] = 1.0  # Another species in the next layer, which this cannot solve
    matrix = matrix.tocsc()

    arguments = (matrix.data, matrix.indices, matrix.indptr, 0.3, 4)
    layered, *parts = web.extract_layers(*arguments)
    expected_layered, *expected = linear._extract_layers(*arguments)
    assert layered == expected_layered == (not coupled_reactions)
    if layered:
        for part, expected_part in zip(parts, expected):
            np.testing.assert_allclose(part, expected_part, rtol=1e-15)


@pytest.mark.parametrize("co_ratio", [0.1, 1, 2])
# When cooler, some species are below the smallest abundance of 1e-50, so their reactions do not cancel out
@pytest.mark.parametrize("temperature", [800, 1200, 2500])
def test_equilibrium(web, temperature, co_ratio):
    """Every reaction and its reverse must cancel out, and the elements must add up."""
    network = web.default_network_loader("venot-methanol-2020-reduced")
    temperature = np.full(9, temperature) * u.K
    pressure = np.logspace(2, -6, 9) * u.bar
    vmr = web.equilibrium(network, temperature, pressure, metallicity=10, co_ratio=co_ratio)

    atoms = {e: np.array([s.element_makeup.get(e, 0) for s in network.species]) @ vmr for e in "HCON"}
    np.testing.assert_allclose(atoms["O"] / atoms["H"], 10 ** (8.73 - 11), rtol=1e-9)
    np.testing.assert_allclose(atoms["N"] / atoms["H"], 10 ** (7.86 - 11), rtol=1e-9)
    np.testing.assert_allclose(atoms["C"] / atoms["O"], co_ratio, rtol=1e-9)

    _, (production, loss) = network.compute_reactions(vmr, temperature, pressure, with_production_loss=True)
    for species in network.species:
        # Some reactions of these two have no matching reverse in the network
        if species.input_formula in ("HOCHO", "CO2", "He"):
            continue
        made, lost = (sum(r.dens_krate for r in side[species]) for side in (production, loss))
        np.testing.assert_allclose(made, lost, rtol=1e-5, err_msg=str(species))


@pytest.mark.parametrize(("temperature", "steady"), [(567, False), (1800, True)])
def test_run(web, temperature, steady):
    """The cool planet must not stop in the first steps, where it hardly changes."""
    messages = []
    settings = {
        "planet": "gj1214b",
        "temperature": temperature,
        "kzz": 1e9,
        "metallicity": 1,
        "co_ratio": 0.5,
        "starlight": False,
    }
    web.run(json.dumps(settings), lambda message: messages.append(json.loads(message)), num_layers=15)

    start, *steps, end = messages
    assert start["type"] == "start"
    assert end == {"type": "end", "success": True, "steady": steady}
    assert len(start["pressure"]) == 15
    times = [step["time"] for step in steps]
    assert times[0] == 0
    assert times == sorted(times)
    assert times[-1] > 1e4
    assert np.shape([step["vmr"] for step in steps]) == (len(steps), len(web.SPECIES), 15)
