"""Compare a full solution against a stored reference."""

import pathlib

import numpy as np
import pytest

DATA = pathlib.Path(__file__).parent / "data" / "hd209458_reduced"


def test_hd209458_reduced_matches_reference(monkeypatch):
    """Rosenbrock reproduces the steady state found independently with VODE."""
    pytest.importorskip("acepython")

    from freckll.io.dispatcher import load_freckll_input

    # The input file refers to its profiles by relative path
    monkeypatch.chdir(DATA)
    solver, kwargs = load_freckll_input("input.yml")

    result = solver.solve(**kwargs)

    assert result["success"]
    np.testing.assert_allclose(result["no_norm_vmr"].sum(axis=1), 1.0, rtol=1e-6)

    with open(DATA / "reference.csv") as f:
        f.readline()
        species = f.readline().strip().split(",")[1:]
        reference = np.loadtxt(f, delimiter=",", unpack=True)[1:]

    final = result["vmr"][-1]
    for name, expected in zip(species, reference):
        actual = final[result["species"].index(name)]
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-15, err_msg=name)
