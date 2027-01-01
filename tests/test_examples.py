"""Test that the example input files work."""

from pathlib import Path

import numpy as np
import pytest

PLANETS = sorted((Path(__file__).parent.parent / "examples" / "planets").glob("*.yml"))


@pytest.mark.parametrize("filename", PLANETS, ids=lambda f: f.stem)
def test_planet(filename, monkeypatch):
    pytest.importorskip("acepython")
    from freckll.io.dispatcher import load_freckll_input

    monkeypatch.chdir(filename.parent)
    solver, arguments = load_freckll_input(filename)
    solution = solver.solve(**{**arguments, "t_span": (0.0, 1e-3)})

    assert solution["times"][-1] == pytest.approx(1e-3)
    assert np.all(np.isfinite(solution["vmr"]))
    np.testing.assert_allclose(solution["vmr"][-1].sum(axis=0), 1, rtol=1e-6)
