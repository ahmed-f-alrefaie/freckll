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


def test_hot_planet_conserves_elements(monkeypatch, tmp_path):
    """Very fast reactions must not create or destroy atoms in long steps."""
    pytest.importorskip("acepython")

    from freckll.io.dispatcher import dispatch_input
    from freckll.io.yaml import load_yaml_from_file

    monkeypatch.chdir(DATA)
    settings = load_yaml_from_file("input.yml")
    profile = np.loadtxt("tpprofile.csv")
    profile[:, 1] += 2000
    np.savetxt(tmp_path / "hot.csv", profile)
    settings["atmosphere"]["tp_profile"]["filename"] = str(tmp_path / "hot.csv")
    # Only the longest steps are affected, so do not stop early
    settings["solver"].update(enable_diffusion=True, dn_crit=1e-12, atol=1e-15)
    solver, kwargs = dispatch_input(settings)

    result = solver.solve(**kwargs)

    assert result["success"]
    atoms = np.array([[s.composition_dict.get(e, (0,))[0] for s in result["species"]] for e in ("H", "C", "N", "O")])
    # Molecular diffusion only separates the elements in the upper layers
    start, end = (atoms @ vmr[:, :60] for vmr in (result["initial_vmr"], result["vmr"][-1]))
    np.testing.assert_allclose(end[1:] / end[0], start[1:] / start[0], rtol=1e-5)
