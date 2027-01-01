"""Make the temperature and Kzz profiles of the example planets.

The temperatures come from the analytic model of Guillot (2010), averaged over the planet. They are
realistic enough for an example, but use a profile from a radiative transfer model for research.
"""

from pathlib import Path

import numpy as np
from astropy import constants as const
from astropy import units as u


def guillot_temperature(pressure, mass, radius, distance, star_temperature, star_radius, internal=200 * u.K):
    """Temperature of an irradiated atmosphere, from equation 29 of Guillot (2010)."""
    infrared_opacity = 1e-2 * u.cm**2 / u.g
    gamma = 0.4  # Visible opacity compared to the infrared one
    gravity = const.G * mass / radius**2
    tau = (infrared_opacity * pressure / gravity).decompose().value
    irradiation = star_temperature * np.sqrt((star_radius / distance).decompose().value)

    root3 = np.sqrt(3)
    from_star = 2 / 3 + 1 / (gamma * root3) + (gamma / root3 - 1 / (gamma * root3)) * np.exp(-gamma * tau * root3)
    return (0.75 * internal**4 * (2 / 3 + tau) + 0.75 * irradiation**4 / 4 * from_star) ** 0.25


# Mass and radius of the planet, distance, temperature and radius of the star, and Kzz at each pressure in bar
# Parameters are from the NASA Exoplanet Archive
PLANETS = {
    "hd189733b": (1.13 * u.M_jup, 1.13 * u.R_jup, 0.03126 * u.AU, 5052 * u.K, 0.75 * u.R_sun, lambda p: 1e9 + 0 * p),
    "wasp39b": (0.281 * u.M_jup, 1.279 * u.R_jup, 0.04828 * u.AU, 5485 * u.K, 0.939 * u.R_sun, lambda p: 1e9 + 0 * p),
    "gj436b": (0.07 * u.M_jup, 0.372 * u.R_jup, 0.0291 * u.AU, 3586 * u.K, 0.455 * u.R_sun, lambda p: 1e8 + 0 * p),
    "gj1214b": (
        0.02646 * u.M_jup,
        0.24382 * u.R_jup,
        0.01505 * u.AU,
        3101 * u.K,
        0.2162 * u.R_sun,
        lambda p: 3e7 * p**-0.4,
    ),
    "wasp12b": (1.47 * u.M_jup, 1.965 * u.R_jup, 0.0234 * u.AU, 6265 * u.K, 1.69 * u.R_sun, lambda p: 1e10 + 0 * p),
}

if __name__ == "__main__":
    pressure = np.logspace(2, -6, 100) * u.bar
    for name, (*parameters, kzz) in PLANETS.items():
        temperature = guillot_temperature(pressure, *parameters)
        np.savetxt(
            Path(__file__).parent / f"{name}.csv",
            np.column_stack((pressure.value, temperature.to_value(u.K), kzz(pressure.value))),
            header="Pressure (bar), Temperature (K), Kzz (cm2/s)",
            fmt=["%.5e", "%.2f", "%.5e"],
        )
