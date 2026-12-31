"""Test diffusion computation."""

import pytest


@pytest.mark.parametrize(
    "species_str, expected",
    [("H2O", 13.1), ("H2", 6.12), ("H2O2", 16.84)],
)
def test_diffusion_volume(species_str: str, expected: float) -> None:
    from freckll.diffusion import diffusion_volume
    from freckll.species import SpeciesFormula

    species = SpeciesFormula(species_str)

    volume = diffusion_volume(species)

    assert volume == expected


def test_fuller_matches_binary_diffusion() -> None:
    """A trace species in H2 diffuses with the binary Fuller coefficient."""
    import numpy as np
    from astropy import units as u

    from freckll.diffusion import molecular_diffusion_fuller
    from freckll.species import SpeciesFormula

    species = [SpeciesFormula("H2"), SpeciesFormula("H2O")]
    density = np.array([[1.0], [1e-12]]) * 1e18 / u.cm**3

    result = molecular_diffusion_fuller(species, density, [1000.0] * u.K, [1.0] * u.bar)

    mean_mass = 2 / (1 / 2.01565 + 1 / 18.010565)
    expected = 0.00143 * 1000**1.75 / (mean_mass**0.5 * (6.12 ** (1 / 3) + 13.1 ** (1 / 3)) ** 2)
    np.testing.assert_allclose(result[1, 0].to_value(u.cm**2 / u.s), expected, rtol=1e-6)
