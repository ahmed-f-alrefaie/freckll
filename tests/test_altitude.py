"""Test the hydrostatic altitude."""

import numpy as np
import pytest
from astropy import constants as const
from astropy import units as u
from scipy.integrate import solve_ivp

from freckll.kinetics import AltitudeSolveError, solve_altitude_profile

MASS = 0.714 * u.Mjup
RADIUS = 1.38 * u.Rjup
PRESSURE = np.logspace(2, -7, 130) * u.bar
# From 2500 K and 2.3 u at the bottom to 1000 K and 1.3 u at the top
HEIGHT = np.linspace(0, 1, 130)
TEMPERATURE = (2500 - 1500 * HEIGHT) * u.K
MU = (2.3 - HEIGHT**4) * u.u


def test_altitude_matches_hydrostatic_ode():
    """Every layer thickness matches a tight numerical integration with varying gravity."""
    log_p = np.log(PRESSURE.to_value(u.Pa))
    t_over_mu = (TEMPERATURE / MU).to_value(u.K / u.kg)
    gm = (const.G * MASS).to_value(u.m**3 / u.s**2)
    radius = RADIUS.to_value(u.m)

    def dz_dx(x, z):
        return const.k_B.value * np.interp(x, -log_p, t_over_mu) * (radius + z) ** 2 / gm

    expected = solve_ivp(dz_dx, (-log_p[0], -log_p[-1]), [0.0], t_eval=-log_p, rtol=1e-10, atol=1e-3, max_step=0.05).y[
        0
    ]

    altitude = solve_altitude_profile(TEMPERATURE, MU, PRESSURE, MASS, RADIUS).to_value(u.m)

    assert altitude[0] == 0
    np.testing.assert_allclose(np.diff(altitude), np.diff(expected), rtol=1e-5)


def test_altitude_keeps_the_input_order():
    """Levels may be given in any order."""
    expected = solve_altitude_profile(TEMPERATURE, MU, PRESSURE, MASS, RADIUS)
    order = np.random.default_rng(0).permutation(PRESSURE.size)
    actual = solve_altitude_profile(TEMPERATURE[order], MU[order], PRESSURE[order], MASS, RADIUS)
    np.testing.assert_allclose(actual.value, expected[order].value, rtol=1e-12)


def test_unbound_atmosphere_raises():
    """A hot, light atmosphere on a small planet has no finite altitude."""
    with pytest.raises(AltitudeSolveError):
        solve_altitude_profile(TEMPERATURE, MU, PRESSURE, 1 * u.Mearth, RADIUS)
